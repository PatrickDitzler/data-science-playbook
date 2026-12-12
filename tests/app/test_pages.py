"""Load every app page, set its inputs, and check that results appear."""

from __future__ import annotations

import re
import sys

import pandas as pd
import pytest

from dskit import settings

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

APP = settings.ROOT / "app"
TIMEOUT = 120


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """Pages use samples or made-up data, so the tests never go online."""
    monkeypatch.setattr(settings, "FAST", True)
    monkeypatch.syspath_prepend(str(APP))
    yield
    sys.modules.pop("common", None)


def run(page: str) -> AppTest:
    app = AppTest.from_file(str(APP / page), default_timeout=TIMEOUT)
    app.run()
    assert not app.exception, app.exception
    return app


def guide_modules():
    """Import the guide text the same way the pages do. The fixture puts app/ on the path."""
    import content
    import guide

    return content, guide


GUIDED = {
    "survival": "pages/1_Survival_predictor.py",
    "threshold": "pages/2_Threshold_explorer.py",
    "segmentation": "pages/3_Segmentation_explorer.py",
    "forecast": "pages/4_Forecast_playground.py",
    "sentiment": "pages/5_Sentiment.py",
    "feedback": "pages/6_Feedback_themes.py",
    "pinn": "pages/8_Physics_informed_network.py",
}


def test_home_lists_every_section():
    content, _ = guide_modules()
    app = run("Home.py")
    assert app.title[0].value == "Data Science Playbook"
    folders = sorted(path.name for path in (settings.ROOT / "templates").glob("[0-9]*"))
    assert [section["key"] for section in content.SECTIONS] == folders  # one card a problem type
    shown = " ".join(block.value for block in app.markdown)
    for number, section in enumerate(content.SECTIONS, start=1):
        assert f"{number:02d}. {section['title']}" in shown


def test_goal_chooser_points_to_a_section_for_every_goal():
    content, _ = guide_modules()
    keys = {section["key"]: section["title"] for section in content.SECTIONS}
    app = run("Home.py")
    for goal, (key, *_) in content.GOALS.items():
        app.selectbox[0].set_value(goal).run()
        assert not app.exception
        assert keys[key] in app.success[0].value


def test_finder_links_examples_and_gives_a_template_command():
    app = run("Home.py")
    app.text_input[0].set_value("survey cleaning").run()
    assert not app.exception
    assert "dskit new 01-data-wrangling/cleaning_pipeline" in app.code[0].value
    app.selectbox[1].select_index(1).run()
    assert not app.exception
    assert "candy-survey-cleaning/README.md" in texts(app)
    app.text_input[0].set_value("zzznothing").run()
    assert not app.exception and "No matches" in app.info[0].value


def test_every_category_has_a_color_and_an_icon():
    content, guide = guide_modules()
    icons = [section["icon"] for section in content.SECTIONS]
    assert len(set(icons)) == len(icons)  # each section has its own icon
    for section in content.SECTIONS:
        assert section["color"] in guide.EDGES
        assert section["icon"].startswith(":material/") and section["icon"].endswith(":")
    for family in {section["family"] for section in content.SECTIONS}:  # one color a family
        members = [section for section in content.SECTIONS if section["family"] == family]
        assert len({section["color"] for section in members}) == 1
    for page in content.PAGES.values():  # every page header takes its section's look
        assert page["section"] in guide.BY_KEY


@pytest.mark.parametrize("key", list(GUIDED))
def test_page_has_guide_blocks(key):
    _, guide = guide_modules()
    app = run(GUIDED[key])
    headings = [subheader.value for subheader in app.subheader]
    for heading in guide.OPENING + guide.CLOSING:
        assert heading in headings, heading
    assert headings.index(guide.OPENING[-1]) < headings.index(guide.CLOSING[0])


def test_every_page_word_is_in_the_glossary():
    content, guide = guide_modules()
    for page in content.PAGES.values():
        for word in page["words"]:
            assert guide.define(word), word
        assert (settings.ROOT / "templates" / f"{page['template']}.py").exists()


def test_survival_predictor():
    app = run("pages/1_Survival_predictor.py")
    first = app.metric[0].value
    app.radio[0].set_value("male").run()
    app.selectbox[0].set_value(3).run()
    app.number_input[0].set_value(60.0).run()
    assert not app.exception
    assert app.metric[0].value.endswith("%") and app.metric[0].value != first
    assert "in 100 passengers" in texts(app)
    assert "Always guessing 'did not survive' would be right" in texts(app)  # the baseline


def test_survival_background_keeps_passengers_with_no_age():
    import common

    known_age = common.survival_inputs(common.dataset("titanic"))["age"].notna()
    assert not known_age.all()  # the test means nothing if every age is known
    background = common.survival_background()
    assert background["age"].isna().any()
    app = run("pages/1_Survival_predictor.py")
    assert f"over {len(background)} sampled passengers." in texts(app)


def test_content_puts_dskit_on_the_path(monkeypatch):
    src = str(settings.ROOT / "src")
    monkeypatch.setattr(sys, "path", [entry for entry in sys.path if entry != src])
    monkeypatch.delitem(sys.modules, "content", raising=False)
    import content  # noqa: F401 - imported for its effect on the path

    assert src in sys.path  # pages that skip common.py can still import dskit


def test_glossary_lookup_needs_the_exact_heading(monkeypatch):
    _, guide = guide_modules()
    monkeypatch.setattr(guide, "glossary", lambda: {"MAE / RMSE": "the miss.", "Model": "a rule."})
    assert guide.define("MAE / RMSE") == "the miss."
    with pytest.raises(KeyError):
        guide.define("MAE")


def test_explanation_panels_have_guide_blocks():
    content, _ = guide_modules()
    for key, block in content.EXPLAIN.items():
        assert {"what", "why", "try", "look_for"} <= set(block), key
        assert block["try"], key


def texts(app: AppTest) -> str:
    return " ".join(block.value for block in [*app.markdown, *app.caption])


def plain_words_line(app: AppTest) -> str:
    """The survival panel's "In plain words" sentence."""
    prefix = "In plain words: the average"
    return next(block.value for block in app.markdown if block.value.startswith(prefix))


def survival_panel_matches_the_tile(app: AppTest) -> None:
    """The panel explains the passenger on the tile: the average plus the pushes is the tile."""
    tile = float(app.metric[0].value.rstrip("%"))
    plain = plain_words_line(app)
    base, total, chance = (float(number) for number in re.findall(r"[-+]?\d+\.?\d*", plain))
    assert abs(chance - tile) <= 0.5  # the tile shows a whole percent
    assert abs(base + total - chance) <= 0.11  # shown to one decimal, so the sum is visible
    assert abs(base + app.dataframe[0].value["shap_points"].sum() - tile) <= 1


def test_survival_why_panel_changes_with_the_passenger():
    app = run("pages/1_Survival_predictor.py")
    shown = texts(app)
    for part in ["Why this prediction?", "Across everyone", "What to look for"]:
        assert part in shown, part
    assert "learned from" in shown  # the ranking says it uses the training passengers
    survival_panel_matches_the_tile(app)
    numbers = app.dataframe[0].value
    assert list(numbers["fact"]) and numbers["shap_points"].notna().all()
    plain = plain_words_line(app)

    app.radio[0].set_value("male").run()
    app.selectbox[0].set_value(3).run()
    app.number_input[0].set_value(60.0).run()
    assert not app.exception
    survival_panel_matches_the_tile(app)
    after = app.dataframe[0].value
    sex = after.set_index("fact").loc["Sex"]
    assert sex["value"] == "male" and sex["shap_points"] < 0  # being male lowers the chance
    assert after.set_index("fact").loc["Age", "value"] == "60.0"
    assert not numbers.equals(after)
    assert plain not in texts(app)


def test_threshold_explorer():
    app = run("pages/2_Threshold_explorer.py")
    recall_default = app.metric[1].value
    app.slider[0].set_value(0.2).run()
    assert not app.exception
    assert float(app.metric[1].value) >= float(recall_default)
    assert "no longer a fair test" in texts(app)
    assert not app.dataframe
    app.button[0].click().run()
    assert not app.exception
    table = app.dataframe[0].value
    assert list(table.index) == ["Always say no", "Threshold 0.20"]
    assert table["False alarms"].iloc[0] == 0
    assert (table["Found"] + table["Missed"]).nunique() == 1
    app.slider[0].set_value(0.8).run()
    assert not app.exception and not app.button
    pd.testing.assert_frame_equal(table, app.dataframe[0].value)


def test_threshold_slider_does_not_score_test_people(monkeypatch):
    import common

    trained = common.train_income_model()
    assert len(trained["validation"]) == 91
    calls = []
    predict = trained["model"].predict_proba

    def track(rows):
        calls.append(rows.index)
        return predict(rows)

    monkeypatch.setattr(trained["model"], "predict_proba", track)
    monkeypatch.setattr(common, "income_model", lambda: trained)
    app = run("pages/2_Threshold_explorer.py")
    app.slider[0].set_value(0.37).run()
    assert not calls
    app.button[0].click().run()
    app.slider[0].set_value(0.91).run()
    assert not app.exception
    assert len(calls) == 1 and calls[0].equals(trained["X_test"].index)


def test_segmentation_explorer():
    app = run("pages/3_Segmentation_explorer.py")
    assert len(app.dataframe) == 1
    assert "EmployeeNumber" not in app.multiselect[0].options  # an ID is not a feature
    app.slider[0].set_value(3).run()
    assert not app.exception
    assert len(app.dataframe[0].value) == 4  # three clusters plus the overall row
    app.multiselect[0].set_value(["Age"]).run()
    assert app.warning


def test_forecast_playground():
    app = run("pages/4_Forecast_playground.py")
    table = app.dataframe[0].value
    assert {"Last value", "Same month last year"} <= set(table.index) and len(table) == 5
    assert "MSE" not in table.columns  # every column shown is explained in the caption
    app.radio[0].set_value("Airline passengers (yearly totals)").run()
    app.slider[0].set_value(0.7).run()
    assert not app.exception
    table = app.dataframe[0].value
    assert "Last value" in table.index and len(table) == 4
    best = table["MAE"].idxmin()  # the winner sentence can name a naive forecast
    assert any(block.value.startswith(f"In plain words: **{best}**") for block in app.markdown)
    assert "no longer a fair test" in texts(app)


def test_forecast_window_longer_than_the_yearly_series():
    app = run("pages/4_Forecast_playground.py")
    app.slider[1].set_value(12).run()
    assert "Moving average (12)" in app.dataframe[0].value.index
    app.radio[0].set_value("Airline passengers (yearly totals)").run()
    assert not app.exception, app.exception
    table = app.dataframe[0].value
    assert "Moving average (9)" in table.index and table["MAE"].notna().all()
    assert "so the window is 9, not 12" in texts(app)


def test_data_note_does_not_call_a_whole_dataset_small():
    import common

    note = common.data_source("air_passengers")  # the shared sample holds all 144 months
    assert "144 rows" in note and "the shared sample" in note
    assert "FAST mode" in note and "not on this computer" not in note
    assert "small" not in note


def test_data_note_keeps_the_old_sample_label_after_a_download(monkeypatch):
    import common

    from dskit.data import loaders, registry

    sample = loaders.load_dataset("imdb_reviews", fast=True)
    assert sample.attrs["shared_sample"]
    monkeypatch.setattr(settings, "FAST", False)
    monkeypatch.setattr(common, "dataset", lambda name: sample)
    monkeypatch.setattr(registry.Dataset, "is_cached", lambda self: True)
    note = common.data_source("imdb_reviews")
    assert "the shared sample" in note and "practice only" in note and "Restart" in note
    assert "Data: the full dataset" not in note


def test_substitute_data_is_never_reported_as_the_full_dataset(monkeypatch):
    import common

    substitute = pd.DataFrame({"text": ["a forum post"]})
    substitute.attrs["fallback"] = True
    monkeypatch.setattr(settings, "FAST", False)
    monkeypatch.setattr(common, "dataset", lambda name: substitute)
    assert "practice only" in common.data_source("customer_feedback")


def test_sentiment_split_keeps_official_assignments_and_caps_each_pool():
    import common

    reviews = pd.DataFrame({"split": ["train"] * 16_005 + ["test"] * 4_005})
    train, test = common.split_reviews(reviews)
    assert len(train) == 16_000 and train["split"].eq("train").all()
    assert len(test) == 4_000 and test["split"].eq("test").all()
    again_train, again_test = common.split_reviews(reviews)
    assert train.equals(again_train) and test.equals(again_test)
    with pytest.raises(ValueError, match="SPLIT_COLUMN"):
        common.split_reviews(test)


def test_sentiment_split_uses_the_bundled_test_only_file_for_practice():
    import common

    reviews = common.dataset("imdb_reviews")
    assert reviews.attrs["shared_sample"] and set(reviews["split"]) == {"test"}
    train, test = common.split_reviews(reviews)
    assert not train.index.intersection(test.index).size
    assert len(train) + len(test) == len(reviews)
    assert set(train["label"]) == set(test["label"]) == {0, 1}


def test_fetch_hint_names_the_extra_the_download_needs(monkeypatch):
    import importlib.util

    from dskit.data import registry

    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util, "find_spec", lambda name: None if name == "datasets" else find_spec(name)
    )
    assert registry.get("imdb_reviews").how_to_get() == (
        "uv sync --inexact --extra transformers, then uv run poe fetch --only imdb_reviews"
    )
    assert registry.get("titanic").how_to_get() == "uv run poe fetch --only titanic"
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    assert registry.get("imdb_reviews").how_to_get() == "uv run poe fetch --only imdb_reviews"


def test_physics_informed_network():
    pytest.importorskip("torch")
    app = run("pages/8_Physics_informed_network.py")
    labels = [metric.label for metric in app.metric]
    assert labels[:2] == ["plain network: error beyond the data", "PINN: error beyond the data"]
    assert any("FAST mode is on" in warning.value for warning in app.warning)
    app.select_slider[0].set_value(0.0)
    app.slider[0].set_value(5)
    app.button[0].click().run()  # Retrain
    assert not app.exception
    app.button[1].click().run()  # Find the friction
    assert not app.exception
    assert "Friction estimate" in [metric.label for metric in app.metric]


def test_sentiment():
    app = run("pages/5_Sentiment.py")
    app.text_area[0].set_value("wonderful brilliant superb film, loved it").run()
    assert not app.exception
    assert app.metric[0].value == "positive"
    app.text_area[0].set_value("awful boring waste, the worst").run()
    assert app.metric[0].value == "negative"
    assert "held-out reviews" in texts(app)
    assert "random split is for practice only" in texts(app)
    assert "Always guessing the more common label would be right" in texts(app)  # the baseline


def test_sentiment_ignores_html_line_breaks():
    import common

    assert common.clean_review("Great film.<br /><BR>Loved it") == "great film.  loved it"
    app = run("pages/5_Sentiment.py")
    app.text_area[0].set_value("Great film.<br /><br />Loved the cast.").run()
    assert not app.exception
    terms = " ".join(app.dataframe[1].value["term"]).split()  # the model's own weights
    assert "film" in terms and "br" not in terms


def test_sentiment_text_with_no_words_gets_a_plain_sentence():
    app = run("pages/5_Sentiment.py")
    app.text_area[0].set_value("!!! ... ???").run()
    assert not app.exception
    assert "There are no words to explain in this text." in texts(app)
    assert not app.metric
    app.text_area[0].set_value("zzzxxyyzz").run()
    assert not app.exception and not app.metric
    assert "recognizes no words" in app.info[0].value


def test_sentiment_why_panel_marks_the_words_and_changes_with_the_text():
    app = run("pages/5_Sentiment.py")
    shown = texts(app)
    assert "Why this score?" in shown and "500 copies" in shown
    marked = next(block.value for block in app.markdown if "-background[" in block.value)
    assert ":blue-background[**beautiful**]" in marked
    lime_words = app.dataframe[0].value
    app.text_area[0].set_value("awful boring waste, the worst [link](x) $5").run()
    assert not app.exception
    remarked = next(block.value for block in app.markdown if "-background[" in block.value)
    assert remarked != marked and ":orange-background[" in remarked
    assert r"\]\(x\)" in remarked and r"\$5" in remarked  # no link or math: shown as typed
    assert not lime_words.equals(app.dataframe[0].value)
    assert any("Where they agree" in block.value for block in app.markdown)


def test_about():
    app = run("pages/7_About.py")
    assert app.title[0].value == "About"
    assert any("SHAP" in block.value and "LIME" in block.value for block in app.markdown)


def test_feedback_themes_example_and_upload(tmp_path):
    app = run("pages/6_Feedback_themes.py")
    assert len(app.dataframe) == 3  # themes, examples, growth
    assert len(app.dataframe[0].value) == 6
    app.slider[0].set_value(4).run()
    assert not app.exception
    assert len(app.dataframe[0].value) == 4
    app.radio[1].set_value("kmeans").run()
    assert not app.exception


def test_feedback_themes_upload_is_capped():
    from dskit.data import synthetic

    sample = synthetic.make("customer_feedback", n=400)
    big = pd.concat([sample] * 51, ignore_index=True)  # 20,400 rows, over the cap
    app = run("pages/6_Feedback_themes.py")
    app.radio[0].set_value("Upload my own CSV").run()
    app.file_uploader[0].set_value(("mine.csv", big.to_csv(index=False).encode(), "text/csv"))
    app.run()
    assert not app.exception
    assert "20,000" in app.warning[0].value
    app.selectbox[1].set_value("date").run()
    assert not app.exception
    assert len(app.dataframe[0].value) == 6
    assert any("grew the most" in block.value for block in app.markdown)


def upload(app: AppTest, data: bytes) -> AppTest:
    app.radio[0].set_value("Upload my own CSV").run()
    app.file_uploader[0].set_value(("mine.csv", data, "text/csv"))
    app.run()
    assert not app.exception, app.exception
    return app


def test_feedback_themes_empty_file_gets_a_plain_sentence():
    app = upload(run("pages/6_Feedback_themes.py"), b"")
    assert "could not be read" in app.error[0].value


def test_feedback_themes_dated_messages_with_no_text_get_a_plain_sentence():
    from dskit.data import synthetic

    sample = synthetic.make("customer_feedback", n=400)
    dated = sample.index < 5
    sample["date"] = sample["date"].astype(str).where(dated)
    sample.loc[dated, "text"] = ""  # the only dated messages have no words, so no theme
    app = upload(run("pages/6_Feedback_themes.py"), sample.to_csv(index=False).encode())
    app.selectbox[1].set_value("date").run()
    assert not app.exception, app.exception
    assert any("fewer than two months" in block.value for block in app.info)


def test_feedback_themes_one_month_of_dates_shows_no_trend():
    from dskit.data import synthetic

    sample = synthetic.make("customer_feedback", n=400)
    sample["date"] = "2024-03-05"
    app = upload(run("pages/6_Feedback_themes.py"), sample.to_csv(index=False).encode())
    app.selectbox[1].set_value("date").run()
    assert not app.exception, app.exception
    assert any("fewer than two months" in block.value for block in app.info)
    assert len(app.dataframe) == 2  # themes and examples, with no growth table
    assert not any("percentage points" in block.value for block in app.markdown)


def test_feedback_themes_reads_a_latin_1_file():
    from dskit.data import synthetic

    sample = synthetic.make("customer_feedback", n=400)
    sample["text"] = sample["text"] + " café"
    app = upload(run("pages/6_Feedback_themes.py"), sample.to_csv(index=False).encode("latin-1"))
    assert not app.error
    assert len(app.dataframe[0].value) == 6


def test_feedback_trend_accepts_mixed_offsets_and_reports_coverage():
    from dskit.data import synthetic

    sample = synthetic.make("customer_feedback", n=400)
    sample["date"] = ["2025-01-10T12:00:00-05:00", "2025-05-01T12:00:00+02:00"] * 200
    sample.loc[0, "date"] = "unknown"
    app = upload(run("pages/6_Feedback_themes.py"), sample.to_csv(index=False).encode())
    app.selectbox[1].set_value("date").run()
    assert not app.exception and len(app.dataframe) == 3
    assert "399 of 400 messages" in texts(app)


def test_theme_names_do_not_repeat_words():
    app = run("pages/6_Feedback_themes.py")
    for method in ["nmf", "kmeans"]:
        app.radio[1].set_value(method).run()
        for name in app.dataframe[0].value["name"]:
            words = name.replace(" / ", " ").split()
            assert len(words) == len(set(words)), name
        assert "{" not in texts(app)  # every caption filled in


def test_feedback_themes_uses_downloaded_issues(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from dskit.data import registry, synthetic

    issues = synthetic.make("customer_feedback", n=300)
    issues["date"] = pd.to_datetime(issues["date"])
    path = tmp_path / "customer_feedback.parquet"
    issues.to_parquet(path, index=False)
    fake = SimpleNamespace(is_cached=lambda: True, raw_path=path)
    monkeypatch.setattr(registry, "get", lambda name: fake)
    monkeypatch.setattr(settings, "FAST", False)
    app = run("pages/6_Feedback_themes.py")
    assert app.radio[0].value == "VS Code issues (real)"
    assert any("300 issues" in caption.value for caption in app.caption)
    assert any("grew the most" in block.value for block in app.markdown)


def test_feedback_flags_browses_and_flags(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "OUTPUT_DIR", tmp_path)
    app = run("pages/9_Feedback_flags.py")
    assert app.title[0].value == "Feedback flags"
    assert "invented data" in app.warning[0].value
    assert not app.dataframe[0].value.empty
    app.selectbox(key="right_node").select_index(1)  # the first fine node as the right one
    app.button[0].click().run()
    assert not app.exception, app.exception
    assert "saved" in app.success[0].value
    from dskit.feedback import flags

    found = flags.read(tmp_path / "feedback_flags_app" / "store.sqlite")
    assert len(found) == 1 and isinstance(found["correct_node"][0], str)
