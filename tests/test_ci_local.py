"""The merge gate's one rule: which test groups a changed file asks for (scripts/ci_local.sh)."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = (ROOT / "scripts" / "ci_local.sh").read_text()
# select_tests and what it calls, as the script has them.
RULE = SCRIPT[SCRIPT.index("gpu=0 audio=0 agents=0") : SCRIPT.index("# A commit already on main")]

pytestmark = pytest.mark.skipif(shutil.which("zsh") is None, reason="the gate is a zsh script")

ALL = {"gpu", "audio", "agents"}


def select(*paths: str) -> tuple[set[str], set[str]]:
    """The groups that run whole, and the test files picked by name."""
    script = f"""set -euo pipefail
root={ROOT} sha=HEAD
{RULE}
select_tests "$@"
print $gpu $audio $agents
print -l $picked"""
    out = subprocess.run(
        ["zsh", "-c", script, "gate", *paths], capture_output=True, text=True, check=True
    ).stdout.splitlines()
    on = dict(zip(("gpu", "audio", "agents"), out[0].split(), strict=True))
    return {group for group, whole in on.items() if whole == "1"}, {p for p in out[1:] if p}


@pytest.mark.parametrize(
    "path",
    [
        "src/kiln/app.py",
        "src/kiln/math.py",
        "src/kiln/agents/agent.py",
        "src/kiln/a_new_folder/thing.py",
        "tests/conftest.py",
        "tests/_sketch.py",
        "pyproject.toml",
        "uv.lock",
        "scripts/ci_local.sh",
        "a_file_no_rule_names",
    ],
)
def test_anything_the_rule_does_not_name_runs_every_test(path):
    assert select(path)[0] == ALL
    assert select("README.md", path)[0] == ALL  # whatever else changed


def test_no_known_change_runs_every_test():
    assert select()[0] == ALL


def test_prose_and_workflows_run_no_window_test():
    assert select("README.md", "CHANGELOG.md", ".github/workflows/ci.yml") == (set(), set())


def test_a_changed_test_file_runs_itself_and_a_deleted_one_nothing():
    assert select("tests/test_fbo.py") == (set(), {"tests/test_fbo.py"})
    assert select("tests/test_no_such_file.py") == (set(), set())


def test_a_page_and_an_example_run_the_tests_that_read_them():
    groups, picked = select("docs/tutorials/shapes.qmd")
    assert not groups and "tests/test_docs_still_frames.py" in picked
    groups, picked = select("examples/09_gui.py")
    assert not groups and {"tests/test_examples.py", "tests/test_remixes.py"} <= picked


def test_drawing_and_sound_code_run_their_whole_groups():
    assert "gpu" in select("src/kiln/graphics/renderer.py")[0]
    assert "gpu" in select("src/kiln/gui/panel.py")[0]
    assert {"gpu", "audio"} <= select("src/kiln/sound/effects.py")[0]


def test_the_script_has_no_syntax_error():
    subprocess.run(["zsh", "-n", ROOT / "scripts" / "ci_local.sh"], check=True)
    assert not re.search(r"ci_scope", SCRIPT)
