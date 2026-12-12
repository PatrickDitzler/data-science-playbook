"""Small adversarial inputs for the project workflow. No model training or downloads."""

import json

import nbformat
import numpy as np
import pandas as pd
import pytest

from dskit import anomaly, cli, nbrun, settings
from dskit.data import load_table
from dskit.data.validation import check_model_table, exploration_rows, marked_split
from dskit.eda.summaries import column_profile, key_counts, measure_summary
from dskit.tabular import model_selection, pipelines


def test_exploration_preserves_records_and_distinguishes_incomplete_keys():
    frame = pd.DataFrame({"id": [1, 1, 2, None, None], "x": [0, 0, 3, None, 4]})
    original = frame.copy()
    profile = column_profile(frame)
    assert profile.loc["id", "distinct present"] == 2
    assert (profile["present"] + profile["missing"] == len(frame)).all()
    assert key_counts(frame, ["id"]) == {
        "rows with incomplete keys": 2,
        "distinct complete keys": 2,
        "rows sharing a complete key": 2,
    }
    assert measure_summary(frame, ["x"]).loc["x"].tolist() == [4, 0, 1.5, 4]
    pd.testing.assert_frame_equal(frame, original)
    with pytest.raises(ValueError, match="Columns"):
        key_counts(frame, ["missing"])
    with pytest.raises(ValueError, match="number columns"):
        measure_summary(frame.astype(str), ["x"])
    with pytest.raises(ValueError, match="infinite"):
        measure_summary(frame.assign(x=np.inf), ["x"])
    with pytest.raises(ValueError, match="No rows"):
        column_profile(frame.iloc[:0])


def test_exploration_keeps_labels_separate_and_asks_about_missing_inputs():
    frame = pd.DataFrame({"feature": [1, None, 3], "group": [None, "a", "b"]})
    with pytest.raises(ValueError, match="also an input"):
        exploration_rows(frame, ["feature", "group"], label="group")
    with pytest.raises(ValueError, match="1 of 3"):
        exploration_rows(frame, ["feature"], label="group")
    complete = exploration_rows(frame, ["feature"], label="group", drop_incomplete=True)
    assert complete["feature"].tolist() == [1, 3] and complete["group"].isna().sum() == 1
    with pytest.raises(ValueError, match="Every row"):
        exploration_rows(frame.iloc[[1]], ["feature"], drop_incomplete=True)


def test_first_project_runs_on_an_offline_checkout(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "projects_dir", lambda: tmp_path / "projects")
    monkeypatch.setattr(settings, "FAST", False)
    monkeypatch.setenv("DSKIT_DATA_DIR", str(tmp_path / "empty"))
    project = cli.new("01-data-wrangling/explore_table", "attendance")
    source = project / "explore_table.py"
    target = cli.run(str(source), 60)
    assert "395 rows and 33 columns" in target.read_text(encoding="utf8")
    cli.main(["status", str(source)])
    assert "Source and uv.lock match" in capsys.readouterr().out
    saved = target.read_bytes()
    preview = cli.run(str(source), 60, ["MEASURES=['absences']"], fast=True)
    assert preview.name == "explore_table.fast.ipynb"
    assert "not results" in preview.read_text(encoding="utf8")
    assert target.read_bytes() == saved
    notebook = json.loads(saved)
    notebook["cells"][0]["source"] = ["Edited after execution"]
    target.write_text(json.dumps(notebook), encoding="utf-8")
    with pytest.raises(SystemExit, match="changed after execution"):
        cli.status(str(source))
    source.write_text("# changed", encoding="utf-8")
    with pytest.raises(SystemExit, match="source changed"):
        cli.status(str(source))


def test_project_run_uses_strict_loading_and_separate_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "projects_dir", lambda: tmp_path)
    monkeypatch.setattr(settings, "OUTPUT_DIR", tmp_path / "out")
    monkeypatch.setattr(settings, "FAST", False)
    monkeypatch.delenv("DSKIT_OUTPUT_DIR", raising=False)
    source = cli.new("01-data-wrangling/explore_table", "example") / "explore_table.py"

    def capture(path, **kwargs):
        assert kwargs["strict"]
        expected = tmp_path / "out" / "projects" / "example"
        assert kwargs["output_dir"] == (expected / "fast" if kwargs["fast"] else expected)
        return nbrun.RunResult(nbformat.v4.new_notebook(), 0, [])

    monkeypatch.setattr(nbrun, "execute", capture)
    cli.run(str(source), 60)
    cli.run(str(source), 60, fast=True)
    with pytest.raises(SystemExit, match="published notebook"):
        cli.run(str(settings.ROOT / "templates/01-data-wrangling/explore_table.py"), 60)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"NUMERIC": ["answer"]}, "also an input"),
        ({"NUMERIC": ["a", "a"]}, "only once"),
        ({"NUMERIC": ["unknown"]}, "Missing columns"),
        ({"METRIC": "F1"}, "METRIC"),
        ({"POSITIVE_LABEL": "1"}, "POSITIVE_LABEL"),
        ({"TRIES": [{"model": "tree"}]}, "dummy"),
    ],
)
def test_no_silent_redefinition_of_targets_features_or_scores(changes, message):
    frame = pd.DataFrame({"a": [8, 2], "answer": [0, 1]})
    config = {"NUMERIC": ["a"], "CATEGORICAL": [], "TARGET": "answer", "POSITIVE_LABEL": 1}
    check_model_table(frame, config)
    with pytest.raises(ValueError, match=message):
        check_model_table(frame, config | changes)
    with pytest.raises(ValueError, match="no target"):
        check_model_table(frame.assign(answer=[1, None]), config)


def test_strict_project_never_substitutes_a_bundled_file(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(settings, "STRICT", True)
    monkeypatch.setattr(settings, "DATA_DIR", settings.ROOT / "data")
    with pytest.raises(FileNotFoundError):
        load_table("sample/student_performance.csv")
    sample = load_table(settings.SAMPLE_DIR / "student_performance.csv")
    assert sample.attrs["shared_sample"]
    assert "Practice only" in capsys.readouterr().out
    mounted = tmp_path / "mounted"
    mounted.mkdir()
    (mounted / "mine.csv").write_text("a,b\n1,2\n", encoding="utf8")
    monkeypatch.setattr(settings, "DATA_DIR", mounted)
    assert load_table("mine.csv").shape == (1, 2)


def test_quick_check_samples_only_the_assigned_test_rows():
    frame = pd.DataFrame({"part": ["train"] * 50 + ["test"] * 100})
    train, test = marked_split(frame, "part", test_limit=32)
    assert len(test) == 32 and test["part"].eq("test").all()
    assert len(train) == 50 and train["part"].eq("train").all()
    assert test.equals(marked_split(frame, "part", test_limit=32)[1])
    assert len(marked_split(frame, "part")[1]) == 100
    with pytest.raises(ValueError, match="test_limit"):
        marked_split(frame, "part", test_limit=0)


def test_split_assignments_are_binding():
    frame = pd.DataFrame({"part": ["  Train", "TEST"]}, index=[5, 3])
    train, test = marked_split(frame, "part")
    assert train.index.tolist() == [5] and test.index.tolist() == [3]
    for bad in (frame.iloc[:1], frame.assign(part=["train", None]), frame.assign(part=["a", "b"])):
        with pytest.raises(ValueError, match="SPLIT_COLUMN"):
            marked_split(bad, "part")
    with pytest.raises(ValueError, match="SPLIT_COLUMN"):
        marked_split(frame, "typo")
    assert load_table("imdb_reviews", fast=True).attrs["shared_sample"]


def test_anomaly_check_labels_cannot_become_features():
    frame = pd.DataFrame({"value": [3, 4], "truth": [1, 0]})
    for ignore in ([], ["truth"]):
        inputs, flags = anomaly.anomaly_inputs(frame, ignore, "truth", 1)
        assert list(inputs) == ["value"] and flags.tolist() == [1, 0]
    with pytest.raises(ValueError, match="incomplete"):
        anomaly.anomaly_inputs(frame.assign(truth=[None, 1]), [], "truth", 1)
    with pytest.raises(ValueError, match="finite"):
        anomaly.flag_top([np.nan, 1], 0.5)


def test_model_comparison_cannot_rank_an_undefined_score(monkeypatch):
    monkeypatch.setattr(model_selection, "cross_val_score", lambda *a, **kw: np.array([1, np.nan]))
    with pytest.raises(ValueError, match="undefined"):
        model_selection.compare_models(
            {"bad": None}, [], [], pipelines.build_preprocessor(["x"]), scoring="roc_auc"
        )
