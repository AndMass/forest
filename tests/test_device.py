import pytest

from forest.device import select_device


def test_cpu_is_always_available():
    assert select_device("cpu") == "cpu"


def test_auto_returns_a_known_device():
    assert select_device("auto") in {"mps", "cuda", "cpu"}


def test_invalid_preference_is_rejected():
    with pytest.raises(ValueError):
        select_device("tpu")
