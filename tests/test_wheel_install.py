"""Issue #71 acceptance criterion: exercise an actual wheel/PyPI install.

Every other test in this suite runs through the `uv run` environment,
where `loki` is vendored (`loki-ifs` resolved via uv, often from a cached
wheel already imported once in-process by another test). That path never
exercises the fragile first-import loki-ifs has under Python 3.12 (a
re-entrant `import logging` inside `loki/logging.py` that can resolve to
itself instead of the stdlib — see `cli._warm_loki`). The GitHub Action
self-test (`.github/workflows/action-selftest.yml`) catches it in CI, but
nothing in `pytest` does, so a regression here is invisible to
`uv run pytest` while still breaking every `pip install fortranspire`.

This test builds the real wheel, installs it into a throwaway venv with
plain `pip` (no uv, no vendored/cached loki), and runs the three
deterministic CLI verbs (`analyze`, `explain`, `graph`) against the same
fixture the Action self-test uses. It is the regression guard for #71;
do not delete it to "fix" a future failure — a failure here means the
bug is back.

Skipped (not failed) when there is no network, matching the project's own
policy for tests that depend on PyPI reachability.
"""

from __future__ import annotations

import socket
import subprocess
import sys
import venv
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE = REPO_ROOT / "tests" / "fixtures" / "doc_kernel.f90"


def _pypi_reachable() -> bool:
    try:
        socket.create_connection(("pypi.org", 443), timeout=3).close()
        return True
    except OSError:
        return False


pytestmark = pytest.mark.skipif(
    not _pypi_reachable(), reason="no network to PyPI — can't install loki-ifs for a clean test"
)


@pytest.fixture(scope="module")
def wheel_install(tmp_path_factory) -> Path:
    """Build the wheel and pip-install it into a disposable venv. Returns
    the venv's bin/ (or Scripts/ on Windows) directory."""
    work = tmp_path_factory.mktemp("fortranspire-wheel-install")
    dist = work / "dist"

    build = subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(dist)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert build.returncode == 0, f"uv build failed:\n{build.stdout}\n{build.stderr}"

    wheels = list(dist.glob("*.whl"))
    assert wheels, f"no wheel produced in {dist}"

    venv_dir = work / "venv"
    venv.create(venv_dir, with_pip=True)
    bin_dir = venv_dir / ("Scripts" if sys.platform == "win32" else "bin")
    pip = bin_dir / ("pip.exe" if sys.platform == "win32" else "pip")

    install = subprocess.run(
        [str(pip), "install", "--quiet", str(wheels[0])],
        capture_output=True,
        text=True,
    )
    assert install.returncode == 0, f"pip install failed:\n{install.stdout}\n{install.stderr}"

    return bin_dir


def _run_verb(bin_dir: Path, *args: str) -> subprocess.CompletedProcess:
    exe = bin_dir / ("fortranspire.exe" if sys.platform == "win32" else "fortranspire")
    return subprocess.run([str(exe), *args], capture_output=True, text=True, cwd=bin_dir.parent)


def test_analyze_on_a_clean_pip_install_does_not_crash(wheel_install):
    result = _run_verb(wheel_install, "analyze", str(FIXTURE))
    assert "Traceback" not in result.stderr, result.stderr
    assert result.returncode in (0, 1)  # 1 = findings reported, not a crash


def test_explain_on_a_clean_pip_install_does_not_crash(wheel_install):
    result = _run_verb(wheel_install, "explain", str(FIXTURE))
    assert "Traceback" not in result.stderr, result.stderr
    assert result.returncode in (0, 1)


def test_graph_on_a_clean_pip_install_does_not_crash_and_produces_output(wheel_install, tmp_path):
    out = tmp_path / "graph.md"
    result = _run_verb(wheel_install, "graph", str(FIXTURE), "--output", str(out))
    assert "Traceback" not in result.stderr, result.stderr
    assert result.returncode == 0, result.stderr
    # The whole point of #71: on a clean install `graph` must either produce
    # real output or a clear degraded note — never silence into an empty file.
    assert out.exists() and out.stat().st_size > 0, "graph produced an empty file"
