import pandas as pd
import pytest

from dskit.nlp import tagging

TAXONOMY = """theme,subcategory,definition
Editor,typing,Typing and cursor.
Editor,tabs,Tabs and files.
Terminal,shell,The terminal.
other,other,None of the above.
"""


@pytest.fixture
def taxonomy_path(tmp_path):
    path = tmp_path / "taxonomy.csv"
    path.write_text(TAXONOMY, encoding="utf-8")
    return path


def test_load_taxonomy_checks_its_shape(tmp_path, taxonomy_path):
    assert len(tagging.load_taxonomy(taxonomy_path)) == 4
    bad = tmp_path / "bad.csv"
    bad.write_text("theme,subcategory,definition\nEditor,typing,Typing.\n", encoding="utf-8")
    with pytest.raises(ValueError, match="other"):
        tagging.load_taxonomy(bad)
    bad.write_text(TAXONOMY + "Terminal,typing,Again.\n", encoding="utf-8")
    with pytest.raises(ValueError, match="twice"):
        tagging.load_taxonomy(bad)
    bad.write_text("theme,subcategory\nEditor,typing\n", encoding="utf-8")
    with pytest.raises(ValueError, match="columns"):
        tagging.load_taxonomy(bad)


def test_excerpt_cuts_at_a_word():
    assert tagging.excerpt("short  text") == "short text"
    cut = tagging.excerpt("word " * 100, max_chars=20)
    assert len(cut) <= 20
    assert cut.endswith("word...")


def test_build_prompt_lists_every_option_and_masks_contacts(taxonomy_path):
    prompt = tagging.build_prompt("Mail me at a@b.com", tagging.load_taxonomy(taxonomy_path))
    assert "Terminal | shell: The terminal." in prompt
    assert "a@b.com" not in prompt
    assert "[email]" in prompt


def test_parse_answer_accepts_only_pairs_from_the_list(taxonomy_path):
    table = tagging.load_taxonomy(taxonomy_path)
    good = tagging.parse_answer("**Theme:** editor\nSubcategory: Tabs.\nQuote: tab closes", table)
    assert good == {"theme": "Editor", "subcategory": "tabs", "quote": "tab closes"}
    assert tagging.parse_answer("Theme: Terminal\nSubcategory: tabs", table) is None
    assert tagging.parse_answer("Theme: Editor", table) is None
    assert tagging.parse_answer("It is about tabs.", table) is None


def test_tag_saves_answers_and_reuses_them(tmp_path, taxonomy_path, monkeypatch):
    monkeypatch.delenv("DSKIT_LLM_BASE_URL", raising=False)
    calls = []

    def fake_ask(prompts, model, **_):
        calls.append(len(prompts))
        return ["Theme: Terminal\nSubcategory: shell\nQuote: shell"] * (len(prompts) - 1) + [
            "no idea"
        ]

    answers = tmp_path / "answers.csv"
    texts = ["the shell hangs", "the prompt is slow", "the shell hangs", "a third"]
    first = tagging.tag(texts, taxonomy_path, answers, "m", batch_size=2, ask=fake_ask)
    assert calls == [2, 1]  # three distinct texts, in batches of two
    assert first["format_failure"].tolist() == [False, True, False, True]
    assert len(pd.read_csv(answers)) == 3
    again = tagging.tag(texts, taxonomy_path, answers, "m", ask=fake_ask)
    assert calls == [2, 1]  # nothing new to ask
    pd.testing.assert_frame_equal(first, again)
    tagging.tag(texts[:1], taxonomy_path, answers, "another model", ask=fake_ask)
    assert calls == [2, 1, 1]  # a new model does not reuse old answers
    tagging.tag(texts[:1], taxonomy_path, answers, "m", ask=fake_ask, max_new_tokens=99)
    assert calls == [2, 1, 1, 1]  # nor does a longer answer limit
    tagging.tag(texts[:1], taxonomy_path, answers, "m", ask=fake_ask, device="cpu")
    assert calls == [2, 1, 1, 1]  # the device does not change the answer
    monkeypatch.setenv("DSKIT_LLM_BASE_URL", "http://localhost:8000/v1")
    monkeypatch.setenv("DSKIT_LLM_MODEL", "m")
    tagging.tag(texts[:1], taxonomy_path, answers, "m", ask=fake_ask)
    assert calls == [2, 1, 1, 1, 1]  # nor does an endpoint
    assert "localhost" not in answers.read_text(encoding="utf-8")


def test_summarize_counts_format_failures_apart():
    tags = pd.DataFrame(
        {
            "theme": ["Editor", "Editor", None, "Terminal"],
            "subcategory": ["tabs", "tabs", None, "shell"],
            "source": ["a", "b", "a", "a"],
        }
    )
    counts = tagging.summarize(tags)
    assert counts.loc[("Editor", "tabs"), "items"] == 2
    assert counts.loc[("format failure", "format failure"), "share %"] == 25.0
    by_source = tagging.summarize(tags, by="source")
    assert by_source["a"].sum() == pytest.approx(100, abs=0.2)
