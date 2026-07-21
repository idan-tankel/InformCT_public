"""Dummy failing test to verify the CI pipeline catches test failures."""
import pytest


def test_dummy_always_fails():
    """This test is intentionally designed to fail and verify CI detects it."""
    assert False, "Intentional failure: CI pipeline is working correctly if you see this!"
