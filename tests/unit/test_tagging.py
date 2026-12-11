import json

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


def test_the_subject_of_the_feedback_can_be_set(taxonomy_path):
    table = tagging.load_taxonomy(taxonomy_path)
    # The default wording is unchanged, so answers saved before still match their keys.
    assert tagging.build_prompt("slow", table).startswith(
        "Sort this feedback about a code editor into one theme and one subcategory."
    )
    assert "about a bank's phone app into" in tagging.build_prompt(
        "slow", table, subject="a bank's phone app"
    )
    asked = []

    def spy(text, instructions, options, **found):
        asked.append(instructions)
        return {**fake_decide(text, instructions, options), "choice": "Editor"}

    tagging.decide_pair("tabs close", table, spy)
    assert asked == [
        "Which theme best describes this feedback about a code editor?",
        "Which subcategory of the theme 'Editor' best describes this feedback about a code editor?",
    ]
    asked.clear()
    tagging.decide_pair("tabs close", table, spy, subject="a bank's phone app")
    assert all(question.endswith("about a bank's phone app?") for question in asked)


def test_the_default_subject_keeps_the_saved_decisions_keys(tmp_path, taxonomy_path, monkeypatch):
    monkeypatch.setenv("DSKIT_DECISIONS_API_KEY", "secret-key")
    monkeypatch.delenv("DSKIT_DECISIONS_BASE_URL", raising=False)
    monkeypatch.delenv("DSKIT_DECISIONS_MODEL", raising=False)
    answers = tmp_path / "answers.csv"
    tagging.tag(
        ["the shell hangs"], taxonomy_path, answers, backend="decisions", decide=fake_decide
    )
    # The key as it was built when the subject was fixed in the questions.
    old_questions = [
        "Which theme best describes this feedback about a code editor?",
        "Which subcategory of the theme '{theme}' best describes this feedback about a code editor?",
    ]
    name = (
        tagging.decisions.describe()
        + " at "
        + tagging._short_hash(tagging.decisions.endpoint()["base_url"])
    )
    old_key = tagging.answer_key(
        json.dumps([*old_questions, "the shell hangs"]), taxonomy_path, name
    )
    assert pd.read_csv(answers)["key"].tolist() == [old_key]
    tagging.tag(
        ["the shell hangs"], taxonomy_path, answers, backend="decisions", decide=fake_decide,
        subject="a bank's phone app",
    )  # fmt: skip
    assert len(pd.read_csv(answers)) == 2  # another subject is another question


def test_the_local_chat_model_is_loaded_once_for_all_batches(tmp_path, taxonomy_path, monkeypatch):
    monkeypatch.delenv("DSKIT_LLM_BASE_URL", raising=False)
    loads, seen = [], []

    def fake_load(model_id):
        loads.append(model_id)
        return "the model", "the tokenizer"

    def fake_ask_local(prompts, model_id, **options):
        seen.append(options)
        return ["Theme: Terminal\nSubcategory: shell\nQuote: shell"] * len(prompts)

    monkeypatch.setattr(tagging.llm, "load_local", fake_load)
    monkeypatch.setattr(tagging.llm, "ask_local", fake_ask_local)
    answers = tmp_path / "answers.csv"
    texts = [f"the shell hangs {i}" for i in range(5)]
    tagging.tag(texts, taxonomy_path, answers, "m", batch_size=2, max_new_tokens=40)
    assert loads == ["m"]  # three batches, one load
    assert len(seen) == 3
    assert all(options["model"] == "the model" for options in seen)
    assert all(options["tokenizer"] == "the tokenizer" for options in seen)
    # The loaded model is not part of the key: a second run asks nothing and loads nothing.
    tagging.tag(texts, taxonomy_path, answers, "m", batch_size=2, max_new_tokens=40)
    assert loads == ["m"] and len(seen) == 3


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


def fake_decide(text, instructions, options, **_):
    """Answer like a decisions model: the theme Terminal, else the first option offered."""
    choice = "Terminal" if "Terminal" in options else next(iter(options))
    if "refuse" in text:
        return {"choice": None, "probabilities": None, "cost": 0.5, "input_tokens": 10,
                "failure": "refusal"}  # fmt: skip
    probabilities = {option: 0.0 for option in options} | {choice: 0.8}
    return {"choice": choice, "probabilities": probabilities, "cost": 1.0, "input_tokens": 10,
            "failure": None}  # fmt: skip


def test_decide_pair_asks_the_theme_then_its_subcategories(taxonomy_path):
    table = tagging.load_taxonomy(taxonomy_path)
    seen = []

    def spy(text, instructions, options, **found):
        seen.append((instructions, dict(options), found))
        return fake_decide(text, instructions, options)

    pair = tagging.decide_pair("the shell hangs", table, spy, model="m")
    assert seen[0][1] == {"Editor": "typing: Typing and cursor.; tabs: Tabs and files.",
                          "Terminal": "shell: The terminal.", "other": "other: None of the above."}  # fmt: skip
    assert len(seen) == 1  # Terminal has one subcategory, so no second question
    assert seen[0][2] == {"model": "m"}
    assert pair["subcategory"] == "shell"
    assert pair["cost"] == 1.0


def test_tag_with_the_decisions_backend_saves_probabilities(tmp_path, taxonomy_path, monkeypatch):
    monkeypatch.delenv("DSKIT_DECISIONS_API_KEY", raising=False)
    answers = tmp_path / "answers.csv"
    with pytest.raises(ValueError, match="DSKIT_DECISIONS_API_KEY"):
        tagging.tag(["x"], taxonomy_path, answers, backend="decisions", decide=fake_decide)
    monkeypatch.setenv("DSKIT_DECISIONS_API_KEY", "secret-key")
    calls = []

    def counted(*args, **kwargs):
        calls.append(args[0])
        return fake_decide(*args, **kwargs)

    texts = ["the shell hangs", "please refuse this"]
    tags = tagging.tag(texts, taxonomy_path, answers, backend="decisions", decide=counted)
    assert tags["theme"].iloc[0] == "Terminal"
    assert tags["theme"].isna().iloc[1]
    assert tags["format_failure"].tolist() == [False, True]
    assert tags["confidence"].tolist()[0] == pytest.approx(0.8)  # 0.8 times 1.0
    assert tags["cost"].tolist() == [1.0, 0.5]
    assert json.loads(tags["answer"][0])["theme_probabilities"]["Terminal"] == 0.8
    assert "secret-key" not in answers.read_text(encoding="utf-8")
    again = tagging.tag(texts, taxonomy_path, answers, backend="decisions", decide=counted)
    assert len(calls) == 2  # nothing new to ask
    pd.testing.assert_frame_equal(tags, again)
    chat = tagging.tag(texts[:1], taxonomy_path, answers, "m", ask=lambda p, m, **_: ["x"])
    assert not tagging.has_probabilities(chat)  # the chat backend never mixes with these
    assert tagging.has_probabilities(tags)
    with pytest.raises(ValueError, match="backend"):
        tagging.tag(texts, taxonomy_path, answers, backend="other")


def test_needs_person_and_accuracy_by_band():
    tags = pd.DataFrame({"confidence": [0.95, 0.6, 0.3, None]})
    assert tagging.needs_person(tags, threshold=0.5).index.tolist() == [2, 3]
    table = tagging.accuracy_by_band(tags["confidence"], [True, False, True, False])
    assert table["items"].tolist() == [1, 1, 1, 1]
    assert table.index.tolist() == ["under 0.5", "0.5 to under 0.8", "0.8 and over",
                                    "no confidence"]  # fmt: skip
    assert table.loc["0.8 and over", "accuracy"] == 1.0
