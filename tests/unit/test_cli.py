from __future__ import annotations

import pytest

from dskit import cli


def test_new_copies_template(tmp_path, monkeypatch):
    templates = tmp_path / "templates" / "00-demo"
    templates.mkdir(parents=True)
    (templates / "demo.py").write_text("# %%\nCONFIG = {}\n", encoding="utf-8")
    monkeypatch.setattr(cli, "templates_dir", lambda: tmp_path / "templates")
    assert cli.available() == ["00-demo/demo"]
    target = cli.new("00-demo/demo", str(tmp_path / "proj"))
    assert (target / "demo.py").read_text(encoding="utf-8").startswith("# %%")
    assert "CONFIG" in (target / "README.md").read_text(encoding="utf-8")
    with pytest.raises(SystemExit):
        cli.new("00-demo/demo", str(tmp_path / "proj"))
    with pytest.raises(SystemExit):
        cli.new("00-demo/missing", str(tmp_path / "other"))


def test_readme_run_command_works(tmp_path, monkeypatch):
    """The command the new README gives runs the notebook and saves the .ipynb."""
    import re
    import shlex

    templates = tmp_path / "templates" / "00-demo"
    templates.mkdir(parents=True)
    (templates / "demo.py").write_text("# %%\nanswer = 6 * 7\nprint(answer)\n", encoding="utf-8")
    monkeypatch.setattr(cli, "templates_dir", lambda: tmp_path / "templates")
    monkeypatch.setattr(cli, "projects_dir", lambda: tmp_path / "projects")
    monkeypatch.chdir(tmp_path)
    cli.new("00-demo/demo", "proj")
    readme = (tmp_path / "projects" / "proj" / "README.md").read_text(encoding="utf-8")
    command = shlex.split(re.search(r"`uv run (dskit run [^`]+)`", readme).group(1))
    assert command[:2] == ["dskit", "run"]
    cli.main(command[1:])
    saved = (tmp_path / "projects" / "proj" / "demo.ipynb").read_text(encoding="utf-8")
    assert '"42' in saved and '"execution_count": 1' in saved


def test_new_puts_a_plain_name_under_projects(tmp_path, monkeypatch, capsys):
    templates = tmp_path / "templates" / "00-demo"
    templates.mkdir(parents=True)
    (templates / "demo.py").write_text("# %%\nCONFIG = {}\n", encoding="utf-8")
    monkeypatch.setattr(cli, "templates_dir", lambda: tmp_path / "templates")
    monkeypatch.setattr(cli, "projects_dir", lambda: tmp_path / "projects")
    cli.main(["new", "00-demo/demo", "my-project"])
    assert (tmp_path / "projects" / "my-project" / "demo.py").exists()
    out = capsys.readouterr().out
    assert out.splitlines() == [
        "Created projects/my-project",
        (
            "Next: edit the CONFIG cell in projects/my-project/demo.py, "
            "then run: uv run dskit run projects/my-project/demo.py"
        ),
        f"Git ignores projects/my-project; to keep it safe, see {cli.OWN_WORK}",
    ]


def test_gitignore_and_ruff_cover_projects():
    root = cli.settings.ROOT
    assert "projects/" in (root / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert '"projects"' in (root / "pyproject.toml").read_text(encoding="utf-8")


def test_dskit_doctor_runs_the_doctor(monkeypatch):
    from dskit import doctor

    called = []
    monkeypatch.setattr(doctor, "main", lambda argv=None: called.append(argv))
    cli.main(["doctor"])
    cli.main(["doctor", "--datasets"])
    assert called == [[], ["--datasets"]]


def test_new_uses_a_dot_slash_name_as_given(tmp_path, monkeypatch):
    templates = tmp_path / "templates" / "00-demo"
    templates.mkdir(parents=True)
    (templates / "demo.py").write_text("# %%\nCONFIG = {}\n", encoding="utf-8")
    monkeypatch.setattr(cli, "templates_dir", lambda: tmp_path / "templates")
    monkeypatch.setattr(cli, "projects_dir", lambda: tmp_path / "projects")
    monkeypatch.chdir(tmp_path)
    cli.new("00-demo/demo", "./here")
    assert (tmp_path / "here" / "demo.py").exists()
    assert not (tmp_path / "projects").exists()


def test_new_writes_the_template_name_with_forward_slashes(tmp_path, monkeypatch):
    templates = tmp_path / "templates" / "00-demo"
    templates.mkdir(parents=True)
    (templates / "demo.py").write_text("# %%\nCONFIG = {}\n", encoding="utf-8")
    monkeypatch.setattr(cli, "templates_dir", lambda: tmp_path / "templates")
    target = cli.new("00-demo\\demo", str(tmp_path / "proj"))
    readme = (target / "README.md").read_text(encoding="utf-8")
    assert "00-demo/demo" in readme and "\\" not in readme


def test_build_with_no_matching_notebook_fails(capsys):
    from dskit import build_notebooks

    assert build_notebooks.main(["--only", "zzz-no-such-notebook"]) == 1
    assert "nothing was built" in capsys.readouterr().out


def test_new_copies_the_decision_brief(tmp_path):
    """Every project starts with the decision brief, and the README says to fill it in first."""
    target = cli.new("03-regression/tabular_regression", str(tmp_path / "proj"))
    assert (target / "decision_brief.md").read_text(encoding="utf-8").startswith("# Decision brief")
    readme = (target / "README.md").read_text(encoding="utf-8")
    first_step = readme.split("\n1. ")[1]
    assert first_step.startswith("Fill in `decision_brief.md`")
