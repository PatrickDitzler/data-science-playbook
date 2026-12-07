"""Load every app page, set its inputs and check that results appear."""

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
    at = AppTest.from_file(str(APP / page), default_timeout=TIMEOUT)
    at.run()
    assert not at.exception, at.exception
    return at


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


def test_home_lists_all_ten_sections():
    content, _ = guide_modules()
    at = run("Home.py")
    assert at.title[0].value == "Data Science Playbook"
    assert len(content.SECTIONS) == 10
    shown = " ".join(m.value for m in at.markdown)
    for number, section in enumerate(content.SECTIONS, start=1):
        assert f"{number:02d}. {section['title']}" in shown


def test_goal_chooser_points_to_a_section_for_every_goal():
    content, _ = guide_modules()
    keys = {section["key"]: section["title"] for section in content.SECTIONS}
    at = run("Home.py")
    for goal, (key, *_) in content.GOALS.items():
        at.selectbox[0].set_value(goal).run()
        assert not at.exception
        assert keys[key] in at.success[0].value


def test_every_category_has_a_colour_and_an_icon():
    content, guide = guide_modules()
    icons = [section["icon"] for section in content.SECTIONS]
    assert len(set(icons)) == len(icons)  # each section has its own icon
    for section in content.SECTIONS:
        assert section["color"] in guide.EDGES
        assert section["icon"].startswith(":material/") and section["icon"].endswith(":")
    for family in {section["family"] for section in content.SECTIONS}:  # one colour a family
        assert len({s["color"] for s in content.SECTIONS if s["family"] == family}) == 1
    for page in content.PAGES.values():  # every page header takes its section's look
        assert page["section"] in guide.BY_KEY


@pytest.mark.parametrize("key", list(GUIDED))
def test_page_has_guide_blocks(key):
    _, guide = guide_modules()
    at = run(GUIDED[key])
    headings = [s.value for s in at.subheader]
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
    at = run("pages/1_Survival_predictor.py")
    first = at.metric[0].value
    at.radio[0].set_value("male").run()
    at.selectbox[0].set_value(3).run()
    at.number_input[0].set_value(60.0).run()
    assert not at.exception
    assert at.metric[0].value.endswith("%") and at.metric[0].value != first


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


def texts(at: AppTest) -> str:
    return " ".join(m.value for m in [*at.markdown, *at.caption])


def survival_panel_matches_the_tile(at: AppTest) -> None:
    """The panel explains the passenger on the tile: the average plus the pushes is the tile."""
    tile = float(at.metric[0].value.rstrip("%"))
    plain = next(m.value for m in at.markdown if m.value.startswith("In plain words: the average"))
    base, total, chance = (float(n) for n in re.findall(r"[-+]?\d+\.?\d*", plain))
    assert chance == tile
    assert abs(base + total - tile) <= 1  # the shown numbers are rounded
    assert abs(base + at.dataframe[0].value["shap_points"].sum() - tile) <= 1


def test_survival_why_panel_changes_with_the_passenger():
    at = run("pages/1_Survival_predictor.py")
    shown = texts(at)
    for part in ["Why this prediction?", "Across everyone", "What to look for"]:
        assert part in shown, part
    assert "learned from" in shown  # the ranking says it uses the training passengers
    survival_panel_matches_the_tile(at)
    numbers = at.dataframe[0].value
    assert list(numbers["fact"]) and numbers["shap_points"].notna().all()
    plain = next(m.value for m in at.markdown if m.value.startswith("In plain words: the average"))
    at.radio[0].set_value("male").run()
    at.selectbox[0].set_value(3).run()
    at.number_input[0].set_value(60.0).run()
    assert not at.exception
    survival_panel_matches_the_tile(at)
    after = at.dataframe[0].value
    sex = after.set_index("fact").loc["Sex"]
    assert sex["value"] == "male" and sex["shap_points"] < 0  # being male lowers the chance
    assert after.set_index("fact").loc["Age", "value"] == "60.0"
    assert not numbers.equals(after)
    assert plain not in texts(at)


def test_threshold_explorer():
    at = run("pages/2_Threshold_explorer.py")
    recall_default = at.metric[1].value
    at.slider[0].set_value(0.2).run()
    assert not at.exception
    assert float(at.metric[1].value) >= float(recall_default)
    assert "no longer a fair test" in texts(at)


def test_segmentation_explorer():
    at = run("pages/3_Segmentation_explorer.py")
    assert len(at.dataframe) == 1
    assert "EmployeeNumber" not in at.multiselect[0].options  # an ID is not a feature
    at.slider[0].set_value(3).run()
    assert not at.exception
    assert len(at.dataframe[0].value) == 4  # three clusters plus the overall row
    at.multiselect[0].set_value(["Age"]).run()
    assert at.warning


def test_forecast_playground():
    at = run("pages/4_Forecast_playground.py")
    table = at.dataframe[0].value
    assert {"Last value", "Same month last year"} <= set(table.index) and len(table) == 5
    assert "MSE" not in table.columns  # every column shown is explained in the caption
    at.radio[0].set_value("Airline passengers (yearly totals)").run()
    at.slider[0].set_value(0.7).run()
    assert not at.exception
    table = at.dataframe[0].value
    assert "Last value" in table.index and len(table) == 4
    best = table["MAE"].idxmin()  # the winner sentence can name a naive forecast
    assert any(m.value.startswith(f"In plain words: **{best}**") for m in at.markdown)
    assert "no longer a fair test" in texts(at)


def test_physics_informed_network():
    pytest.importorskip("torch")
    at = run("pages/8_Physics_informed_network.py")
    labels = [m.label for m in at.metric]
    assert labels[:2] == ["plain network: error beyond the data", "PINN: error beyond the data"]
    at.select_slider[0].set_value(0.0)
    at.slider[0].set_value(5)
    at.button[0].click().run()  # Retrain
    assert not at.exception
    at.button[1].click().run()  # Find the friction
    assert not at.exception
    assert "Friction estimate" in [m.label for m in at.metric]


def test_sentiment():
    at = run("pages/5_Sentiment.py")
    at.text_area[0].set_value("wonderful brilliant superb film, loved it").run()
    assert not at.exception
    assert at.metric[0].value == "positive"
    at.text_area[0].set_value("awful boring waste, the worst").run()
    assert at.metric[0].value == "negative"
    assert "held-out reviews" in texts(at)


def test_sentiment_text_with_no_words_gets_a_plain_sentence():
    at = run("pages/5_Sentiment.py")
    at.text_area[0].set_value("!!! ... ???").run()
    assert not at.exception
    assert "There are no words to explain in this text." in texts(at)


def test_sentiment_why_panel_marks_the_words_and_changes_with_the_text():
    at = run("pages/5_Sentiment.py")
    shown = texts(at)
    assert "Why this score?" in shown and "500 copies" in shown
    marked = next(m.value for m in at.markdown if "-background[" in m.value)
    assert ":blue-background[**beautiful**]" in marked
    lime_words = at.dataframe[0].value
    at.text_area[0].set_value("awful boring waste, the worst [link](x) $5").run()
    assert not at.exception
    new = next(m.value for m in at.markdown if "-background[" in m.value)
    assert new != marked and ":orange-background[" in new
    assert r"\]\(x\)" in new and r"\$5" in new  # no link or maths: the text shows as typed
    assert not lime_words.equals(at.dataframe[0].value)
    assert any("Where they agree" in m.value for m in at.markdown)


def test_about():
    at = run("pages/7_About.py")
    assert at.title[0].value == "About"
    assert any("SHAP" in m.value and "LIME" in m.value for m in at.markdown)


def test_feedback_themes_example_and_upload(tmp_path):
    at = run("pages/6_Feedback_themes.py")
    assert len(at.dataframe) == 3  # themes, examples, growth
    assert len(at.dataframe[0].value) == 6
    at.slider[0].set_value(4).run()
    assert not at.exception
    assert len(at.dataframe[0].value) == 4
    at.radio[1].set_value("kmeans").run()
    assert not at.exception


def test_feedback_themes_upload_is_capped():
    from dskit.data import synthetic

    sample = synthetic.make("customer_feedback", n=400)
    big = pd.concat([sample] * 51, ignore_index=True)  # 20,400 rows, over the cap
    at = run("pages/6_Feedback_themes.py")
    at.radio[0].set_value("Upload my own CSV").run()
    at.file_uploader[0].set_value(("mine.csv", big.to_csv(index=False).encode(), "text/csv"))
    at.run()
    assert not at.exception
    assert "20,000" in at.warning[0].value
    at.selectbox[1].set_value("date").run()
    assert not at.exception
    assert len(at.dataframe[0].value) == 6
    assert any("grew the most" in m.value for m in at.markdown)


def upload(at: AppTest, data: bytes) -> AppTest:
    at.radio[0].set_value("Upload my own CSV").run()
    at.file_uploader[0].set_value(("mine.csv", data, "text/csv"))
    at.run()
    assert not at.exception, at.exception
    return at


def test_feedback_themes_empty_file_gets_a_plain_sentence():
    at = upload(run("pages/6_Feedback_themes.py"), b"")
    assert "could not be read" in at.error[0].value


def test_feedback_themes_reads_a_latin_1_file():
    from dskit.data import synthetic

    sample = synthetic.make("customer_feedback", n=400)
    sample["text"] = sample["text"] + " café"
    at = upload(run("pages/6_Feedback_themes.py"), sample.to_csv(index=False).encode("latin-1"))
    assert not at.error
    assert len(at.dataframe[0].value) == 6


def test_theme_names_do_not_repeat_words():
    at = run("pages/6_Feedback_themes.py")
    for method in ["nmf", "kmeans"]:
        at.radio[1].set_value(method).run()
        for name in at.dataframe[0].value["name"]:
            words = name.replace(" / ", " ").split()
            assert len(words) == len(set(words)), name
        assert "{" not in texts(at)  # every caption filled in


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
    at = run("pages/6_Feedback_themes.py")
    assert at.radio[0].value == "VS Code issues (real)"
    assert any("300 issues" in c.value for c in at.caption)
    assert any("grew the most" in m.value for m in at.markdown)
