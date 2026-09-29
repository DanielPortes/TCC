import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "thesis" / "run_all.sh"
BASH = shutil.which("bash")
pytestmark = pytest.mark.skipif(BASH is None, reason="bash indisponivel")


def _run(*args, env=None):
    return subprocess.run([BASH, str(SCRIPT), *args], capture_output=True, text=True, env=env, timeout=60)


def test_script_is_valid_bash_with_lf_line_endings():
    assert subprocess.run([BASH, "-n", str(SCRIPT)]).returncode == 0
    assert b"\r" not in SCRIPT.read_bytes()


@pytest.mark.parametrize("lanes", ["0", "3", "4", "x"])
def test_lanes_above_gpu_limit_are_refused(lanes):
    result = _run("--lanes", lanes)
    assert result.returncode == 2 and "--lanes" in result.stderr


def test_smoke_requires_a_separate_output_directory(monkeypatch):
    import os

    env = {k: v for k, v in os.environ.items() if k != "THESIS_OUTPUT_DIR"}
    result = _run("--smoke", env=env)
    assert result.returncode == 2 and "THESIS_OUTPUT_DIR" in result.stderr


def test_unknown_argument_is_refused():
    assert _run("--nao-existe").returncode == 2
