"""Change CONFIG and the data and output folders without editing a file."""

from __future__ import annotations

import json
import os

import nbformat
import pytest

from dskit import cli, nbrun, settings
from dskit.finetune import device as ft_device


def test_values_are_read_as_python_when_they_can_be():
    assert nbrun.parse_value("0.2") == 0.2
    assert nbrun.parse_value("True") is True
    assert nbrun.parse_value("[1, 2]") == [1, 2]
    assert nbrun.parse_value("data/my file.csv") == "data/my file.csv"
    assert nbrun.parse_value("gpu") == "gpu"


def test_command_line_beats_environment():
    env = {"DSKIT_SET_TEST_SIZE": "0.3", "DSKIT_SET_DEVICE": "cpu", "OTHER": "1"}
    found = nbrun.parse_overrides(["TEST_SIZE=0.2", "NAME = a=b"], environ=env)
    assert found == {"TEST_SIZE": 0.2, "DEVICE": "cpu", "NAME": "a=b"}


def test_a_pair_without_equals_is_a_clear_error():
    with pytest.raises(SystemExit, match="KEY=VALUE"):
        nbrun.parse_overrides(["TEST_SIZE"], environ={})


def _notebook(*sources):
    notebook = nbformat.v4.new_notebook()
    notebook.cells = [nbformat.v4.new_code_cell(source) for source in sources]
    return notebook


def test_the_change_goes_right_after_the_config_cell():
    notebook = _notebook("import os", 'CONFIG = {"A": 1}', "print(CONFIG)")
    nbrun.add_overrides(notebook, {"A": 2})
    assert "CONFIG.update(_changes)" in notebook.cells[2].source
    assert notebook.cells[3].source == "print(CONFIG)"
    nbrun.add_overrides(notebook, {})  # nothing to change: nothing added
    assert len(notebook.cells) == 4


def test_a_notebook_without_config_cannot_take_changes():
    with pytest.raises(SystemExit, match="no CONFIG cell"):
        nbrun.add_overrides(_notebook("x = 1"), {"A": 2})


def test_dskit_run_set_changes_config(tmp_path, monkeypatch):
    source = tmp_path / "demo.py"
    source.write_text(
        '# %%\nCONFIG = {"SIZE": 1, "NAME": "a"}\n\n# %%\nprint(CONFIG["SIZE"] * 10, CONFIG["NAME"])\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("DSKIT_SET_NAME", "from-env")
    cli.main(["run", str(source), "--set", "SIZE=4"])
    notebook = json.loads(source.with_suffix(".ipynb").read_text(encoding="utf-8"))
    outputs = [output for cell in notebook["cells"] for output in cell.get("outputs", [])]
    printed = "".join("".join(output.get("text", "")) for output in outputs)
    assert "40 from-env" in printed


def test_a_misspelled_key_stops_the_run(tmp_path, monkeypatch):
    source = tmp_path / "demo.py"
    source.write_text('# %%\nCONFIG = {"SIZE": 1}\n', encoding="utf-8")
    monkeypatch.delenv("DSKIT_SET_NAME", raising=False)
    with pytest.raises(Exception, match="SIZ"):
        cli.main(["run", str(source), "--set", "SIZ=4"])


def test_folders_come_from_the_environment(monkeypatch, tmp_path):
    monkeypatch.delenv("DSKIT_DATA_DIR", raising=False)
    assert settings._folder("DSKIT_DATA_DIR", settings.ROOT / "data") == settings.ROOT / "data"
    monkeypatch.setenv("DSKIT_DATA_DIR", str(tmp_path))
    assert settings._folder("DSKIT_DATA_DIR", settings.ROOT / "data") == tmp_path
    monkeypatch.setenv("DSKIT_DATA_DIR", "elsewhere/data")
    assert settings._folder("DSKIT_DATA_DIR", tmp_path) == settings.ROOT / "elsewhere" / "data"


def test_default_folders():
    if not any(name in os.environ for name in ("DSKIT_DATA_DIR", "DSKIT_OUTPUT_DIR")):
        assert settings.DATA_DIR == settings.ROOT / "data"
        assert settings.OUTPUT_DIR == settings.ROOT / "data" / "outputs"
    assert settings.SAMPLE_DIR == settings.ROOT / "data" / "sample"  # ships with the repo


def test_trained_models_go_to_the_output_folder(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "OUTPUT_DIR", tmp_path / "out")
    assert ft_device.resolve_output_dir("my-model") == tmp_path / "out" / "my-model"
    # CONFIG values that start with models/ land in the same place
    assert ft_device.resolve_output_dir("models/my-model") == tmp_path / "out" / "my-model"
    assert ft_device.resolve_output_dir(tmp_path / "abs") == tmp_path / "abs"
    assert ft_device.show_path(settings.ROOT / "data" / "x") == "data/x"


def test_own_file_is_found_in_the_data_folder(monkeypatch, tmp_path):
    from dskit.data import load_table

    (tmp_path / "mine.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    monkeypatch.setattr(settings, "DATA_DIR", tmp_path)
    monkeypatch.chdir(settings.ROOT)
    assert load_table("mine.csv").shape == (1, 2)
