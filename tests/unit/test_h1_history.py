"""Historical integrity of the closed H1 series (no torch needed): each signed source digest equals the file in git at the authorization commit."""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("series", ["h1b", "h1c"])
def test_signed_digests_match_git_history(series):
    if shutil.which("git") is None:
        pytest.skip("git is not installed (the pinned image ships files, not history); declared in infra.modal.checks.ENVIRONMENT_SKIPS")
    auth = ROOT / f"research/{series}/authorization.json"
    commit = subprocess.run(
        ["git", "log", "-1", "--format=%H", "--", str(auth)], cwd=ROOT, capture_output=True, text=True
    ).stdout.strip()
    if not commit:
        pytest.skip("no git history available")
    for rel, digest in json.loads(auth.read_text())["execution_sources"].items():
        blob = subprocess.run(["git", "show", f"{commit}:{rel}"], cwd=ROOT, capture_output=True, check=True).stdout
        assert hashlib.sha256(blob).hexdigest() == digest, rel
