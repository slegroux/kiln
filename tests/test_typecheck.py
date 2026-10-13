"""KILN_TYPECHECK=1: beartype checks every call into Kiln against its annotations."""

import os
import subprocess
import sys


def _run(code: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "KILN_TYPECHECK": "1"}
    return subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=120
    )


def test_a_wrong_argument_type_names_the_parameter():
    result = _run("import kiln; kiln.circle('a', 0, 1)")
    assert result.returncode != 0
    assert "BeartypeCallHintParamViolation" in result.stderr
    assert "kiln.graphics.circle() parameter x='a'" in result.stderr


def test_without_beartype_it_says_to_install_it():
    result = _run("import sys; sys.modules['beartype'] = None; import kiln")
    assert result.returncode != 0
    assert "KILN_TYPECHECK=1 checks Kiln's types with beartype" in result.stderr
    assert "pip install beartype" in result.stderr
