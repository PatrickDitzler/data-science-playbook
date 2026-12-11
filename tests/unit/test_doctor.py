"""Each doctor check has an OK case and a NOT OK case, and every NOT OK case has a fix."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from dskit import doctor, extras


def ran(stdout, returncode=0):
    return lambda *args, **kwargs: SimpleNamespace(stdout=stdout, returncode=returncode)


def test_uv_ok():
    check = doctor.check_uv(which=lambda _: "uv", run=ran("uv 0.13.13\n"))
    assert check.ok and check.detail == "uv 0.13.13"


def test_uv_that_does_not_run_is_not_ok():
    check = doctor.check_uv(which=lambda _: "uv", run=ran("", returncode=1))
    assert not check.ok and check.required
    assert "astral.sh/uv/install" in check.fix


@pytest.mark.parametrize("system", ["Windows", "Linux", "Darwin"])
def test_uv_missing_has_install_command(monkeypatch, system):
    monkeypatch.setattr(doctor.platform, "system", lambda: system)
    check = doctor.check_uv(which=lambda _: None)
    assert not check.ok and check.required
    assert "astral.sh/uv/install" in check.fix


def test_python_ok_and_too_old():
    assert doctor.check_python((3, 13, 1)).ok
    old = doctor.check_python((3, 11, 9))
    assert not old.ok and "uv python install" in old.fix


@pytest.mark.parametrize("extra", extras.STANDARD + extras.LARGE)
def test_extra_ok_and_missing(extra):
    ok = doctor.check_extra(extra, installed=lambda _: True, needed_by=lambda _: ["demo"])
    assert ok.ok and "demo" in ok.detail
    missing = doctor.check_extra(extra, installed=lambda _: False, needed_by=lambda _: [])
    assert not missing.ok and missing.fix.startswith("uv sync --inexact")
    assert missing.required == (extra in extras.STANDARD)
    assert f"--extra {extra}" in missing.fix


def test_dataset_ok_and_missing():
    def fake(cached):
        return SimpleNamespace(
            name="demo",
            is_cached=lambda: cached,
            has_sample=lambda: True,
            how_to_get=lambda: "uv run poe fetch --only demo",
        )

    assert doctor.check_dataset(fake(True)).ok
    missing = doctor.check_dataset(fake(False))
    assert not missing.ok and not missing.required
    assert missing.fix == "uv run poe fetch --only demo"


def test_private_dataset_has_no_fix_and_summary_is_one_block():
    private = SimpleNamespace(
        name="mine", kind="local", is_cached=lambda: False, has_sample=lambda: False,
        how_to_get=lambda: "needs the owner's archive",
    )  # fmt: skip
    check = doctor.check_dataset(private)
    assert not check.ok and check.fix == "" and "archive" not in " ".join(check.lines())
    summary = doctor.dataset_summary([check, doctor.Check("d", True, required=False)])
    assert summary.startswith("1 of 2 datasets") and "--datasets" in summary
    assert doctor.dataset_summary([doctor.Check("d", True)]) == "All 1 datasets are downloaded."


def test_app_ok_and_broken():
    assert doctor.check_app(installed=lambda _: True, home_page_runs=lambda: None).ok
    not_installed = doctor.check_app(installed=lambda _: False)
    assert not not_installed.ok and "--extra app" in not_installed.fix
    broken = doctor.check_app(installed=lambda _: True, home_page_runs=lambda: "boom")
    assert not broken.ok and broken.fix


def test_not_ok_lines_show_the_fix():
    lines = doctor.Check("thing", False, "missing", "do this").lines()
    assert lines[0].startswith("NOT OK") and lines[1].strip() == "fix: do this"
    assert (
        doctor.Check("thing", False, "", "x", required=False)
        .lines()[0]
        .startswith("NOT OK (optional)")
    )


def test_require_stops_with_one_sentence(monkeypatch):
    monkeypatch.setattr(extras, "installed", lambda _: False)
    with pytest.raises(SystemExit, match="uv sync --inexact --extra deep"):
        extras.require("deep")


def test_extras_used(tmp_path):
    source = tmp_path / "nb.py"
    source.write_text("import keras\nfrom dskit.finetune import lora\n# dskit.nlp.transformer\n")
    assert extras.extras_used(source) == {"deep", "finetune"}


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("from dskit.deep import pinn\n", {"transformers"}),
        ("from dskit.deep.autoencoder import build_autoencoder\n", {"deep"}),
        ("import numpy, xgboost\n", {"boosting"}),
        ('text = """\nimport torch\nfrom keras import layers\n"""\n', set()),
        ("%matplotlib inline\nimport keras\n", {"deep"}),
    ],
)
def test_extras_used_reads_import_statements(tmp_path, code, expected):
    source = tmp_path / "nb.py"
    source.write_text(code, encoding="utf-8")
    assert extras.extras_used(source) == expected


def test_the_pinn_notebooks_are_listed_under_their_extra():
    assert "physics_informed_network" in extras.needed_by("transformers")


def test_explain_check():
    assert doctor.check_explain().ok
    check = doctor.check_explain(find_spec=lambda name: None)
    assert not check.ok and check.required
    assert "shap" in check.detail and "lime" in check.detail


def test_intel_mac_cannot_install_the_large_extras():
    for extra in extras.LARGE:
        assert "Intel Mac" in extras.no_build(extra, system="Darwin", machine="x86_64")
        assert extras.no_build(extra, system="Darwin", machine="arm64") is None
        assert extras.no_build(extra, system="Windows", machine="AMD64") is None
    assert extras.no_build("boosting", system="Darwin", machine="x86_64") is None


def test_gpu_line_says_yes_or_no():
    assert doctor.check_gpu(nvidia=lambda: True).detail == "yes"
    apple = doctor.check_gpu(nvidia=lambda: False, system="Darwin", machine="arm64")
    assert apple.detail == "yes"
    other = doctor.check_gpu(nvidia=lambda: False, system="Linux", machine="x86_64", usable=True)
    assert other.detail == "yes"
    none = doctor.check_gpu(nvidia=lambda: False, system="Linux", machine="x86_64")
    assert none.ok and none.detail.startswith("no") and "CPU" in none.detail


@pytest.mark.parametrize("system", ["Windows", "Linux"])
def test_gpu_library_lines(system):
    found = {"torch": lambda: ("cuda", "Test GPU"), "xgboost": lambda: (None, "no GPU")}
    ok = doctor.check_gpu_library("torch", found, nvidia=lambda: True, system=system)
    assert ok.ok and '"auto" picks cuda' in ok.detail
    # a GPU is there, but the library cannot use it: point at the GPU setup
    cpu_build = doctor.check_gpu_library("xgboost", found, nvidia=lambda: True, system=system)
    assert not cpu_build.ok and not cpu_build.required
    assert ("-Gpu" if system == "Windows" else "--gpu") in cpu_build.fix
    # no GPU at all is fine
    assert doctor.check_gpu_library("xgboost", found, nvidia=lambda: False, system=system).ok


def test_tensorflow_on_windows_is_stated_plainly():
    check = doctor.check_gpu_library("keras", {}, nvidia=lambda: True, system="Windows")
    assert check.ok and "no GPU build for native Windows" in check.detail


def test_keras_line_needs_tensorflow_installed(monkeypatch):
    monkeypatch.setattr(doctor.platform, "system", lambda: "Windows")
    monkeypatch.setattr(doctor.importlib.util, "find_spec", lambda name: None)
    assert not any("Keras" in check.name for check in doctor.compute_checks())


def test_device_setting_line(monkeypatch):
    monkeypatch.delenv("DSKIT_DEVICE", raising=False)
    assert doctor.check_device_setting() is None
    monkeypatch.setenv("DSKIT_DEVICE", "gpu")
    assert '"gpu"' in doctor.check_device_setting().detail
    monkeypatch.setenv("DSKIT_DEVICE", "cuda")
    assert not doctor.check_device_setting().ok
