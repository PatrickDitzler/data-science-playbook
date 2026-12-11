"""CPU or GPU choice (dskit.device). No GPU is needed: the GPU checks are replaced."""

from __future__ import annotations

import os
import sys

import pytest

from dskit import device


def fake_checks(monkeypatch, **found):
    """Make each library report a GPU (a device name) or none (None)."""
    for library in device.LIBRARIES:
        gpu = found.get(library)
        result = (gpu, "Test GPU") if gpu else (None, "no test GPU")
        monkeypatch.setitem(device.GPU_CHECKS, library, lambda result=result: result)


@pytest.fixture(autouse=True)
def no_env(monkeypatch):
    monkeypatch.delenv("DSKIT_DEVICE", raising=False)


def test_auto_picks_the_gpu_when_the_library_can_use_one(monkeypatch):
    fake_checks(monkeypatch, torch="cuda", xgboost="cuda", keras="gpu")
    assert device.resolve_device("auto", "torch")[0] == "cuda"
    assert device.resolve_device("auto", "xgboost")[0] == "cuda"
    name, reason = device.resolve_device("auto", "keras")
    assert name == "gpu" and "Test GPU" in reason


def test_torch_reports_a_gpu_without_naming_the_card(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    gpu, detail = device._torch_gpu()
    assert gpu == "cuda" and detail == "PyTorch reports a usable GPU (cuda)"


def test_auto_picks_mps_on_apple_silicon(monkeypatch):
    fake_checks(monkeypatch, torch="mps")
    assert device.resolve_device("auto", "torch")[0] == "mps"


def test_auto_without_a_gpu_is_cpu(monkeypatch):
    fake_checks(monkeypatch)
    name, reason = device.resolve_device("auto", "torch")
    assert name == "cpu" and "no test GPU" in reason


def test_cpu_never_looks_for_a_gpu(monkeypatch):
    fake_checks(monkeypatch, torch="cuda")
    monkeypatch.setitem(device.GPU_CHECKS, "torch", lambda: pytest.fail("checked for a GPU"))
    assert device.resolve_device("cpu", "torch") == ("cpu", 'DEVICE is "cpu"')


def test_gpu_with_no_gpu_says_so_and_uses_the_cpu(monkeypatch, capsys):
    fake_checks(monkeypatch)
    assert device.pick("gpu", "torch") == "cpu"
    line = capsys.readouterr().out.strip()
    assert line.startswith("device: cpu (you asked for a GPU, but no test GPU")
    assert line.count("\n") == 0


def test_environment_variable_overrides_config(monkeypatch):
    fake_checks(monkeypatch, torch="cuda")
    monkeypatch.setenv("DSKIT_DEVICE", "CPU")
    assert device.resolve_device("gpu", "torch") == ("cpu", 'DSKIT_DEVICE is "cpu"')


@pytest.mark.parametrize("bad", ["cuda", "fast", ""])
def test_unknown_setting_is_one_clear_error(monkeypatch, bad):
    with pytest.raises(ValueError, match="auto, cpu, gpu"):
        device.resolve_device(bad or "  x  ", "torch")
    with pytest.raises(ValueError, match="library"):
        device.resolve_device("auto", "jax")


def test_keras_on_cpu_hides_the_gpu_before_tensorflow_loads(monkeypatch):
    # monkeypatch puts sys.modules and the variable back after the test
    fake_checks(monkeypatch)
    monkeypatch.setattr(device.platform, "system", lambda: "Linux")
    monkeypatch.delitem(sys.modules, "tensorflow", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert device.pick("cpu", "keras") == "cpu"
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "-1"


def test_keras_on_cpu_leaves_the_gpu_visible_on_windows(monkeypatch):
    # Hiding it would also hide it from PyTorch and XGBoost in the same process.
    fake_checks(monkeypatch)
    monkeypatch.setattr(device.platform, "system", lambda: "Windows")
    monkeypatch.delitem(sys.modules, "tensorflow", raising=False)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert device.pick("cpu", "keras") == "cpu"
    assert "CUDA_VISIBLE_DEVICES" not in os.environ


def test_tensorflow_has_no_gpu_on_native_windows(monkeypatch):
    monkeypatch.setattr(device.platform, "system", lambda: "Windows")
    gpu, detail = device._keras_gpu()
    assert gpu is None and "Windows" in detail


def test_xgboost_has_no_gpu_on_macos(monkeypatch):
    monkeypatch.setattr(device.platform, "system", lambda: "Darwin")
    assert device._xgboost_gpu()[0] is None


def test_nvidia_gpu_without_a_driver_is_false(monkeypatch):
    device.nvidia_gpu.cache_clear()
    monkeypatch.setattr(device.shutil, "which", lambda _: None)
    try:
        assert device.nvidia_gpu() is False
    finally:
        device.nvidia_gpu.cache_clear()
