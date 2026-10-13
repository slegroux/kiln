"""KILN_TYPECHECK=1: beartype checks every call into Kiln against its annotations."""

import os
import subprocess
import sys


def _run(code: str, flag: str = "1") -> subprocess.CompletedProcess:
    env = {**os.environ, "KILN_TYPECHECK": flag}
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
    assert "set KILN_TYPECHECK=0" in result.stderr


def test_the_flag_takes_true_yes_on_in_any_case_and_anything_else_is_off():
    check = "import kiln, sys; sys.exit(0 if 'beartype' in sys.modules else 3)"
    for flag in ("1", "true", "Yes", "ON", " on "):
        assert _run(check, flag).returncode == 0, flag
    for flag in ("0", "false", "No", "OFF", ""):
        assert _run(check, flag).returncode == 3, flag


def test_numpy_numbers_and_number_parameters_pass_as_numbers():
    # The check passes, so the call reaches Kiln, which wants a running App.
    result = _run(
        "import numpy as np, kiln\n"
        "from kiln.gui.parameter import Parameter\n"
        "r = Parameter('r', 5.0, 0.0, 10.0)\n"
        "kiln.circle(np.float32(1), np.int64(2), r)"
    )
    assert result.returncode != 0
    assert "Beartype" not in result.stderr
    assert "need a running App" in result.stderr
