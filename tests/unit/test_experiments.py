from __future__ import annotations

import pandas as pd
import pytest

from dskit.experiments import ExperimentLog, best_of_many


def test_log_records_and_picks_the_best(tmp_path):
    log = ExperimentLog("accuracy")
    log.add("1", "baseline", 0.70, 0.1)
    log.add("2", "bigger model", 0.80, 0.5, train=0.95)
    log.add("3", "same score, later", 0.80)
    table = log.table()
    assert list(table.index) == ["1", "2", "3"]
    assert table.loc["2", "train"] == 0.95
    assert log.best().name == "2"  # ties go to the earlier try
    saved = pd.read_csv(log.save(tmp_path / "log.csv"), index_col="try", dtype={"try": str})
    assert saved.loc["3", "change"] == "same score, later"


def test_log_lower_is_better_and_guards():
    log = ExperimentLog("error", higher_is_better=False)
    with pytest.raises(ValueError, match="empty"):
        log.best()
    assert log.table().empty
    log.add("a", "first", 3.0).add("b", "second", 2.0)
    assert log.best().name == "b"
    with pytest.raises(ValueError, match="already in the log"):
        log.add("a", "again", 1.0)


def test_timed_block_logs_score_and_seconds():
    log = ExperimentLog("accuracy")
    with log.timed("1", "try", note="x") as result:
        result["score"] = 0.9
        result["train accuracy"] = 0.95
    row = log.table().loc["1"]
    assert row["accuracy"] == 0.9 and row["seconds"] >= 0
    assert row["note"] == "x" and row["train accuracy"] == 0.95
    with pytest.raises(KeyError, match="score"), log.timed("2", "no score"):
        pass


def test_best_of_many_grows_with_tries():
    table = best_of_many(0.8, 500, tries=(1, 10, 100), n_sims=500)
    assert abs(table.loc[1, "optimism"]) < 0.005
    assert 0 < table.loc[10, "optimism"] < table.loc[100, "optimism"]
    with pytest.raises(ValueError, match="between 0 and 1"):
        best_of_many(1.5, 100)


def test_best_skips_a_missing_score():
    for higher_is_better, winner in [(True, "3"), (False, "1")]:
        log = ExperimentLog("score", higher_is_better=higher_is_better)
        log.add("1", "first", 0.80).add("2", "failed fit", float("nan")).add("3", "third", 0.92)
        assert log.best().name == winner
    empty = ExperimentLog("score").add("1", "failed fit", float("nan"))
    with pytest.raises(ValueError, match="missing"):
        empty.best()


def test_timed_rejects_a_repeated_name_before_running_the_block():
    log = ExperimentLog("accuracy").add("1", "first", 0.5)
    ran = []
    with pytest.raises(ValueError, match="already in the log"), log.timed("1", "again") as result:
        ran.append(True)
        result["score"] = 0.9
    assert not ran
