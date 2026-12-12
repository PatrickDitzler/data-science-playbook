"""A check or a failed run must leave the published notebook and scores together."""

import json
import os

import nbformat
import pytest

from dskit import build_notebooks, nbrun, settings


@pytest.mark.parametrize("case", ["fast", "warning", "path", "metrics_path", "clean"])
def test_publish_only_checked_full_runs(tmp_path, monkeypatch, case):
    source = tmp_path / "demo.py"
    source.touch()
    target = source.with_suffix(".ipynb")
    metrics = tmp_path / "metrics.json"
    for path in (target, metrics):
        path.write_text("previous", encoding="utf-8")
    monkeypatch.setattr(settings, "ROOT", tmp_path)
    monkeypatch.setattr(nbrun, "notebook_sources", lambda: [source])
    monkeypatch.delenv("DSKIT_BUILD", raising=False)

    def execute(source, *, fast, build_dir, timeout):
        assert fast == (case == "fast")
        notebook = nbformat.v4.new_notebook()
        local = "/home/" + "person"
        if case == "path":
            notebook.cells.append(nbformat.v4.new_markdown_cell(local))
        value = local if case == "metrics_path" else "new"
        (build_dir / metrics.name).write_text(json.dumps(value), encoding="utf-8")
        return nbrun.RunResult(notebook, 1, ["UserWarning"] if case == "warning" else [])

    monkeypatch.setattr(nbrun, "execute", execute)
    status = build_notebooks.main(["--fast"] if case == "fast" else [])
    assert status == (case not in {"fast", "clean"})
    assert "DSKIT_BUILD" not in os.environ
    if case == "clean":
        assert nbformat.read(target, as_version=4).cells == []
        assert json.loads(metrics.read_text(encoding="utf-8")) == "new"
    else:
        assert (
            target.read_text(encoding="utf-8") == metrics.read_text(encoding="utf-8") == "previous"
        )


def test_kernel_stages_scores_before_a_later_warning(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "ROOT", tmp_path)
    source = tmp_path / "demo.py"
    source.write_text(
        "# %%\nfrom dskit.finetune import evaluate\n"
        "assert evaluate.save_metrics({'a': 1})\n"
        "# %%\nimport warnings\nwarnings.warn('check the run')\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(nbrun, "notebook_sources", lambda: [source])
    monkeypatch.setattr(nbrun, "missing_optional", lambda source: [])
    assert build_notebooks.main([]) == 1
    assert list(tmp_path.iterdir()) == [source]
