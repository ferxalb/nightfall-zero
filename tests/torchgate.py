"""Neural-test gate. Locally torch may be absent and the module skips; with RINA_REQUIRE_TORCH=1 (set by the
validation job) a missing torch is a hard import error, so a broken environment can never pass by skipping."""

import os

import pytest


def require_torch():
    if os.environ.get("RINA_REQUIRE_TORCH") == "1":
        import torch

        return torch
    return pytest.importorskip("torch")
