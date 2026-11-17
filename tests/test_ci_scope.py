"""scripts/ci_scope.py: which gate steps a commit's changed paths select.

The expected values are the rules (a docs-only diff reaches no window test, a sound module is
not under a graphics-only test, a shared module selects everything), written here, not read
back from the module's own output. No window, no GPU. The repo's graph is built once, when
this file is imported (collection): the creep guard times a test's setup, and the build is a
second or more of parsing.
"""

import importlib.util
import io
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("ci_scope", ROOT / "scripts" / "ci_scope.py")
ci_scope = importlib.util.module_from_spec(_spec)
sys.modules["ci_scope"] = ci_scope  # dataclasses look their module up here
_spec.loader.exec_module(ci_scope)

GRAPH = ci_scope.build(ROOT)


def scope(*paths):
    return ci_scope.classify(GRAPH, list(paths))


def rows(*paths):
    """{step: (kind, files)} for the paths, on this repo."""
    sc = scope(*paths)
    return {step: (kind, files) for step, kind, _, files in ci_scope.steps(GRAPH, sc)}


def files_of(step, *paths):
    return set(rows(*paths)[step][1])


STEPS = ("full-gpu-slow", "gpu-heavy", "full-audio", "agents-slow", "docs")


def test_a_docs_only_diff_runs_the_docs_steps_and_no_window_audio_or_agents_test():
    got = rows("docs/tutorials/x.qmd", "docs/_freeze/tutorials/x/execute-results/html.json")
    assert got["docs"][0] == "all"
    for step in ("full-gpu-slow", "gpu-heavy", "full-audio", "agents-slow"):
        assert got[step] == ("skip", []), step
    assert scope("docs/tutorials/x.qmd").everything is None


STILL = "tests/test_docs_still_frames.py::test_one_frame_stills_draw_their_second_frame_the_same"


def test_a_changed_docs_page_with_a_still_selects_its_own_still_frame_test_and_no_other_gpu_test():
    got = rows("docs/tutorials/ecosystems.qmd", "docs/_freeze/tutorials/ecosystems/x.json")
    assert got["full-gpu-slow"] == ("files", [f"{STILL}[tutorials/ecosystems.qmd]"])
    assert got["gpu-heavy"] == ("mark", [])  # the still-frame test carries gpu_heavy
    assert got["docs"][0] == "all"
    for step in ("full-audio", "agents-slow"):
        assert got[step] == ("skip", []), step
    two = rows("docs/tutorials/ecosystems.qmd", "docs/tutorials/noise-and-randomness.qmd")
    assert two["full-gpu-slow"][1] == [
        f"{STILL}[tutorials/ecosystems.qmd]",
        f"{STILL}[tutorials/noise-and-randomness.qmd]",
    ]


def test_a_changed_page_with_no_still_frame_test_selects_nothing_extra():
    got = rows("docs/tutorials/classic-synths.qmd")  # its stills are all several frames
    assert got["full-gpu-slow"] == ("skip", [])
    assert got["gpu-heavy"] == ("skip", [])
    assert got["docs"][0] == "all"
    assert rows("docs/index.qmd")["full-gpu-slow"] == ("skip", [])  # not under a still


def test_the_page_selection_is_the_still_frame_test_files_own_pages():
    spec = importlib.util.spec_from_file_location(
        "still_frames_pages", ROOT / "tests" / "test_docs_still_frames.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert hasattr(module, ci_scope.STILL_FUNCTION)
    assert GRAPH.still_pages == {f"docs/{page}" for page in module.PAGES}


def test_a_changed_page_adds_no_node_id_when_its_whole_test_file_is_selected():
    got = rows("docs/tutorials/ecosystems.qmd", "docs/_render.py")  # the helper reaches the file
    assert "tests/test_docs_still_frames.py" in got["full-gpu-slow"][1]
    assert not [f for f in got["full-gpu-slow"][1] if "::" in f]


def test_a_sound_module_selects_the_audio_step_and_the_sound_tests_but_no_graphics_test():
    got = rows("src/kiln/sound/instrument.py")
    assert got["full-audio"][0] == "files"
    assert {"tests/test_sound_realtime.py", "tests/test_sound_sequencer.py"} <= set(
        got["full-audio"][1]
    )
    gpu = set(got["full-gpu-slow"][1])
    assert {"tests/test_sound_engine.py", "tests/test_sound_dsp.py"} <= gpu
    graphics_only = {
        "tests/test_fill_and_stroke.py",
        "tests/test_stroke.py",
        "tests/test_blend.py",
        "tests/test_fbo.py",
        "tests/test_text.py",
        "tests/test_primitives.py",
    }
    assert not gpu & graphics_only
    assert scope("src/kiln/sound/instrument.py").docs  # the API reference is built from src


def test_a_sound_module_the_agents_classes_never_use_leaves_agents_slow_out():
    # dsp/osc.py is the oscillators: the agent-class tests step agents on numba arrays and
    # never play a note
    assert rows("src/kiln/sound/dsp/osc.py")["agents-slow"] == ("skip", [])


def test_the_renderer_selects_the_window_tests_the_examples_and_the_docs_still_frames():
    got = rows("src/kiln/graphics/renderer.py")
    gpu = set(got["full-gpu-slow"][1])
    assert {
        "tests/test_fbo.py",
        "tests/test_stroke.py",
        "tests/test_examples.py",
        "tests/test_docs_still_frames.py",
    } <= gpu
    assert got["gpu-heavy"][0] == "mark"
    # a test that plays a note on the device and draws nothing has nothing to do with the
    # renderer; the audio files that do draw (sound with a window) run
    assert "tests/test_sound_realtime.py" not in got["full-audio"][1]
    assert "tests/test_sound_player.py" in got["full-audio"][1]


def test_a_shader_file_reaches_what_the_graphics_modules_reach():
    shader = files_of("full-gpu-slow", "src/kiln/graphics/shaders/scene.frag")
    assert {"tests/test_fbo.py", "tests/test_examples.py"} <= shader
    assert "tests/test_sound_realtime.py" not in shader


@pytest.mark.parametrize(
    "path",
    [
        "tests/conftest.py",
        "tests/_class_helpers.py",
        "tests/_slow_report.py",
        "pyproject.toml",
        "uv.lock",
        "scripts/ci_local.sh",
        "scripts/ci_scope.py",
        "src/kiln/__init__.py",
        "src/kiln/app.py",
        "src/kiln/_state.py",
        "src/kiln/_window.py",
        "src/kiln/color.py",
        "something/new.txt",
        "src/kiln/brand_new.py",
        "src/kiln/py.typed",
    ],
)
def test_shared_files_and_paths_no_rule_names_select_everything(path):
    sc = scope(path)
    assert sc.everything
    assert {step: kind for step, kind, _, _ in ci_scope.steps(GRAPH, sc)} == dict.fromkeys(
        STEPS, "all"
    )


def test_an_empty_diff_selects_everything():
    # a gate asked to check a commit that matches main has nothing to compare: all of it
    assert scope().everything


def test_a_changed_test_file_selects_itself_and_the_steps_its_marks_need():
    got = rows("tests/test_stroke.py")  # a gpu test file
    assert got["full-gpu-slow"] == ("files", ["tests/test_stroke.py"])
    assert got["full-audio"] == ("skip", [])
    got = rows("tests/test_sound_realtime.py")  # audio and slow
    assert got["full-audio"] == ("files", ["tests/test_sound_realtime.py"])
    assert rows("tests/test_math.py")["full-gpu-slow"][0] == "skip"  # windowless: steps stay whole


def test_a_deleted_test_file_selects_nothing_to_run_and_a_deleted_module_selects_everything():
    assert scope("tests/test_gone.py").everything is None
    assert scope("src/kiln/sound/gone.py").everything


def test_prose_at_the_top_of_the_repo_selects_no_scoped_step():
    got = rows("README.md", "CHANGELOG.md", ".github/workflows/docs.yml")
    assert all(kind == "skip" for kind, _ in got.values())


def test_the_output_lines_are_what_the_gate_reads(capsys, monkeypatch):
    monkeypatch.setattr(ci_scope, "build", lambda repo: GRAPH)  # the graph is not rebuilt per call
    monkeypatch.setattr(sys, "stdin", io.StringIO("docs/tutorials/x.qmd\n\n"))
    assert ci_scope.main(["--paths-from", "-", "--repo", str(ROOT)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "all no 1 changed paths"
    for step in ("full-gpu-slow", "gpu-heavy", "full-audio", "agents-slow"):
        assert any(line.startswith(f"skip  {step} ") for line in lines), step
    assert any(line.startswith("run   docs all ") for line in lines)
    assert not any(line.startswith("file ") for line in lines)

    monkeypatch.setattr(sys, "stdin", io.StringIO("tests/test_stroke.py\n"))
    ci_scope.main(["--paths-from", "-", "--repo", str(ROOT)])
    lines = capsys.readouterr().out.splitlines()
    assert "file  full-gpu-slow tests/test_stroke.py" in lines
    assert any(line.startswith("run   full-gpu-slow files ") for line in lines)

    monkeypatch.setattr(sys, "stdin", io.StringIO("tests/test_stroke.py\n"))
    ci_scope.main(["--paths-from", "-", "--files", "full-gpu-slow", "--repo", str(ROOT)])
    assert capsys.readouterr().out == "tests/test_stroke.py\n"


def test_git_diff_paths_count_a_rename_as_a_change_to_both_names(tmp_path):
    def git(*args):
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )

    git("init", "-q")
    (tmp_path / "old.txt").write_text("one\ntwo\nthree\nfour\n")
    git("add", ".")
    git("commit", "-qm", "a")
    git("mv", "old.txt", "new.txt")
    git("commit", "-qm", "b")
    assert sorted(ci_scope.changed_paths(tmp_path, "HEAD~1", "HEAD")) == ["new.txt", "old.txt"]


# --- completeness: a file added without a home fails here, by name -----------------------------


def test_every_test_file_is_reached_by_some_change_or_uses_a_core_module():
    reached: set[str] = set()
    for node in GRAPH.deps:
        if node not in GRAPH.core and node not in GRAPH.marks:
            reached |= ci_scope._reach(GRAPH, {node})
    orphans = [
        t for t in GRAPH.tests if t not in reached and not GRAPH.core_uses.get(t) and t != ""
    ]
    assert not orphans, (
        f"no change to any module, example, page or script selects {orphans}, and they use no "
        "core module: scripts/ci_scope.py cannot place them (add the rule, or the import it "
        "cannot see)"
    )


def test_every_source_module_selects_a_test_file_or_is_core():
    loose = []
    for module in GRAPH.tree.modules:
        if module in GRAPH.core:
            continue
        reached = ci_scope._reach(GRAPH, {module})
        if not any(n in GRAPH.marks for n in reached):
            loose.append(module)
    assert not loose, f"a change to {loose} selects no test file: scripts/ci_scope.py misses a use"


def test_the_core_is_the_declared_modules_and_the_ones_the_whole_package_uses():
    assert {"kiln", "kiln._state", "kiln._window", "kiln.app"} <= GRAPH.core
    for sub in ("graphics", "sound", "agents", "gui", "video", "midi"):
        assert not any(m == f"kiln.{sub}" or m.startswith(f"kiln.{sub}.") for m in GRAPH.core), sub
    users = GRAPH.units_using()
    for module in GRAPH.core - ci_scope.DECLARED_CORE:
        assert len(users[module]) >= ci_scope.CORE_MIN_UNITS, module


# --- the import graph, on a tiny tree --------------------------------------------------------


def make(tmp_path, files):
    for name, text in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text))
    return tmp_path


FAKE = {
    "src/kiln/__init__.py": """
        from kiln.pkg.mod import thing
        __all__ = ["thing"]
    """,
    "src/kiln/pkg/__init__.py": """
        from kiln.pkg.mod import thing
        from kiln.pkg.other import more
        __all__ = ["thing", "more"]
    """,
    "src/kiln/pkg/mod.py": """
        from . import helper
        def thing():
            return helper.f()
    """,
    "src/kiln/pkg/helper.py": "def f():\n    return 1\n",
    "src/kiln/pkg/other.py": "def more():\n    return 2\n",
    "src/kiln/b.py": "def b():\n    return 3\n",
    "src/kiln/a.py": """
        from kiln import b
        def a():
            return b.b()
    """,
    "src/kiln/c.py": """
        from .b import b as bee
        def c():
            return bee()
    """,
    "tests/test_a.py": """
        import kiln.a
        def test_a():
            assert kiln.a.a() == 3
    """,
    "tests/test_c.py": """
        from kiln import c
        def test_c():
            assert c.c() == 3
    """,
    "tests/test_attr.py": """
        import kiln
        def test_it():
            assert kiln.thing() == 1
    """,
    "tests/test_from.py": """
        from kiln import thing
        def test_it():
            assert thing() == 1
    """,
    "tests/test_alias.py": """
        import kiln.b as bb
        def test_it():
            assert bb.b() == 3
    """,
    "tests/test_more.py": """
        from kiln.pkg import more
        def test_it():
            assert more() == 2
    """,
}


def fake_scope(tmp_path, *paths, extra=None):
    root = make(tmp_path, {**FAKE, **(extra or {})})
    graph = ci_scope.build(root)
    return ci_scope.classify(graph, list(paths)), graph


def test_when_a_imports_b_changing_b_selects_a_tests(tmp_path):
    sc, _ = fake_scope(tmp_path, "src/kiln/b.py")
    # a (from kiln import b), c (a relative `from .b import b as bee`), and the alias test
    assert sc.tests == {"tests/test_a.py", "tests/test_c.py", "tests/test_alias.py"}
    assert sc.everything is None


def test_a_relative_import_and_a_name_the_root_re_exports_reach_the_defining_module(tmp_path):
    sc, _ = fake_scope(tmp_path, "src/kiln/pkg/helper.py")
    # helper <- mod (`from . import helper`) <- `thing`, named as kiln.thing and as
    # `from kiln import thing`
    assert sc.tests == {"tests/test_attr.py", "tests/test_from.py"}


def test_a_facade_package_passes_nothing_on_but_its_own_edit_reaches_its_users(tmp_path):
    # not the tests of `thing`, though the package re-exports both
    sc, _ = fake_scope(tmp_path, "src/kiln/pkg/other.py")
    assert sc.tests == {"tests/test_more.py"}
    sc, _ = fake_scope(tmp_path, "src/kiln/pkg/__init__.py")
    assert sc.tests == {"tests/test_more.py"}  # the one test that names the package


def test_a_change_to_a_test_helper_in_the_tree_or_a_dotted_string_use_is_followed(tmp_path):
    extra = {
        "tests/test_str.py": """
            import pytest
            def test_it():
                pytest.importorskip("kiln.pkg.helper")
        """,
        "tests/test_snippet.py": """
            import subprocess
            def test_it():
                subprocess.run(["python", "-c", "from kiln import b; b.b()"])
        """,
        "tests/test_builds_a_name.py": """
            import importlib
            def test_it():
                importlib.import_module(f"kiln.pkg.{'other'}")
        """,
    }
    sc, _ = fake_scope(tmp_path, "src/kiln/pkg/helper.py", extra=extra)
    assert "tests/test_str.py" in sc.tests
    sc, _ = fake_scope(tmp_path, "src/kiln/b.py", extra=extra)
    assert "tests/test_snippet.py" in sc.tests


def test_a_module_the_package_builds_a_name_for_at_run_time_uses_every_module_under_it(tmp_path):
    extra = {
        "src/kiln/loader.py": """
            import importlib
            def load(name):
                return importlib.import_module(f"kiln.pkg.{name}")
        """,
        "tests/test_loader.py": "from kiln import loader\n",
    }
    sc, _ = fake_scope(tmp_path, "src/kiln/pkg/other.py", extra=extra)
    assert "tests/test_loader.py" in sc.tests


def test_a_module_used_by_five_units_is_core_and_one_used_by_four_is_not(tmp_path):
    extra = {f"src/kiln/u{i}.py": "from kiln import shared\n" for i in range(5)}
    extra["src/kiln/shared.py"] = "X = 1\n"
    for i in range(4):
        extra[f"src/kiln/v{i}.py"] = "from kiln import four\n"
    extra["src/kiln/four.py"] = "Y = 1\n"
    sc, graph = fake_scope(tmp_path, "src/kiln/shared.py", extra=extra)
    assert "kiln.shared" in graph.core and sc.everything
    sc, graph = fake_scope(tmp_path, "src/kiln/four.py", extra=extra)
    assert "kiln.four" not in graph.core and sc.everything is None


def test_a_gpu_test_uses_what_the_window_imports(tmp_path):
    extra = {
        "src/kiln/_window.py": "from kiln import layer\n",
        "src/kiln/layer.py": "L = 1\n",
        "tests/test_win.py": """
            import pytest
            pytestmark = pytest.mark.gpu
            def test_it():
                pass
        """,
    }
    sc, _ = fake_scope(tmp_path, "src/kiln/layer.py", extra=extra)
    assert sc.tests == {"tests/test_win.py"}  # it imports nothing of kiln, but it opens a window


def test_a_data_file_in_a_package_reaches_that_packages_modules(tmp_path):
    extra = {"src/kiln/pkg/shaders/x.frag": "void main() {}\n"}
    sc, _ = fake_scope(tmp_path, "src/kiln/pkg/shaders/x.frag", extra=extra)
    assert sc.tests == {"tests/test_attr.py", "tests/test_from.py", "tests/test_more.py"}


def test_a_page_and_an_example_reach_the_tests_that_read_them(tmp_path):
    extra = {
        "examples/one.py": "import kiln\nkiln.thing()\n",
        "docs/page.qmd": "```{python}\nfrom kiln import b\nb.b()\n```\n",
        "tests/test_examples_like.py": "from conftest import load_example\n",
        "tests/test_pages_like.py": "DOCS = 'docs'\n",
    }
    sc, _ = fake_scope(tmp_path, "src/kiln/b.py", extra=extra)
    assert "tests/test_pages_like.py" in sc.tests  # the page uses b
    assert "tests/test_examples_like.py" not in sc.tests  # the example does not
    sc, _ = fake_scope(tmp_path, "src/kiln/pkg/helper.py", extra=extra)
    assert "tests/test_examples_like.py" in sc.tests  # the example calls kiln.thing
    sc, _ = fake_scope(tmp_path, "examples/one.py", extra=extra)
    assert "tests/test_examples_like.py" in sc.tests
    sc, _ = fake_scope(tmp_path, "docs/page.qmd", extra=extra)
    assert sc.docs and not sc.tests  # Quarto re-executes a changed page: no window test


# --- a file the table's parser cannot read, the docs chain's tests, docs data, nested tests ----


@pytest.mark.parametrize(
    "name, data",
    [
        ("tests/test_broken.py", b"def broken(:\n"),  # newer syntax than the table's Python reads
        ("tests/test_latin.py", b"# caf\xe9\n"),  # not UTF-8
        ("src/kiln/pkg/broken.py", b"class (:\n"),
        ("examples/broken.py", b"x = =\n"),
        ("docs/_broken.py", b"import\n"),
        ("tests/_helper_broken.py", b"def (:\n"),
    ],
)
def test_a_file_the_parser_cannot_read_selects_everything_and_is_named(tmp_path, name, data):
    root = make(tmp_path, FAKE)
    bad = root / name
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_bytes(data)
    graph = ci_scope.build(root)
    assert graph.unparsed == [name]  # named once
    sc = ci_scope.classify(graph, ["src/kiln/b.py"])  # a change that alone selects three tests
    assert sc.everything and name in sc.everything
    assert {step: kind for step, kind, _, _ in ci_scope.steps(graph, sc)} == dict.fromkeys(
        STEPS, "all"
    )
    sc = ci_scope.classify(graph, [name])  # even when the unreadable file is the change itself
    assert sc.everything and name in sc.everything


def test_a_snippet_in_a_test_that_the_parser_cannot_read_is_read_as_text(tmp_path):
    extra = {
        "tests/test_snip.py": """
            import subprocess
            def test_it():
                subprocess.run(["python", "-c", "from kiln import b\\nb.b(:"])
        """,
    }
    sc, _ = fake_scope(tmp_path, "src/kiln/b.py", extra=extra)
    # the snippet does not parse (newer syntax than this Python reads, say): the text scan names it
    assert "tests/test_snip.py" in sc.tests


def test_the_repo_builds_a_graph_without_any_unreadable_file():
    assert GRAPH.unparsed == []  # else every commit selects everything


def test_a_change_to_a_docs_chain_test_runs_the_docs_step_and_no_other_scoped_step():
    got = rows("tests/test_docs_gallery.py")
    assert got["docs"][0] == "all"
    for step in ("full-gpu-slow", "gpu-heavy", "full-audio", "agents-slow"):
        assert got[step] == ("skip", []), step
    assert scope("tests/test_docs_gallery.py").everything is None
    # also when the test file is gone: the docs step's gallery run would name a missing file
    assert scope("tests/test_docs_gone.py").docs is None


def test_the_docs_chain_tests_are_the_ones_ci_local_runs_in_its_docs_gallery_step():
    gate = (ROOT / "scripts" / "ci_local.sh").read_text()
    (line,) = [ln for ln in gate.splitlines() if "step docs-gallery" in ln]
    named = {w for w in line.split() if w.startswith("tests/")}
    assert named == set(ci_scope.DOCS_CHAIN_TESTS)
    ignored = {w[len("--ignore=") :] for w in re.findall(r"--ignore=\S+(?=\))", gate)}
    assert ignored == named  # applied only inside `if (( docs_runs ))`: see the gate
    assert "if (( docs_runs )); then\n  nogallery=(--ignore=" in gate


def test_a_docs_data_file_selects_the_tests_that_name_it():
    got = files_of("full-gpu-slow", "docs/assets/images/haeckel-siphonophorae-59.jpg")
    assert "tests/test_cutout.py" in got  # reads that picture
    assert scope("docs/assets/images/haeckel-siphonophorae-59.jpg").docs
    folder = files_of("full-gpu-slow", "docs/assets/images/another-new-picture.jpg")
    assert "tests/test_cutout.py" in folder or folder == set()  # never an error, never everything
    assert scope("docs/assets/images/another-new-picture.jpg").everything is None
    assert files_of("full-gpu-slow", "docs/_freeze/tutorials/x/figure-html/a.png") == set()
    assert files_of("full-gpu-slow", "docs/brand-dark.scss") == set()  # no test names it


def test_a_deleted_docs_helper_selects_everything_and_a_present_one_its_users():
    assert scope("docs/_no_such_helper.py").everything
    got = rows("docs/_render.py")
    assert got["full-gpu-slow"][0] == "files" and scope("docs/_render.py").everything is None


def test_a_docs_page_that_is_gone_selects_the_tests_that_name_it(tmp_path):
    extra = {
        "docs/keep.qmd": "text\n",
        "tests/test_names_a_page.py": "DOCS = 'docs'\nPAGE = 'docs/gone.qmd'\n",
        "tests/test_names_nothing.py": "DOCS = 'docs'\n",
    }
    sc, _ = fake_scope(tmp_path, "docs/gone.qmd", extra=extra)
    assert sc.tests == {"tests/test_names_a_page.py"}
    sc, _ = fake_scope(tmp_path, "docs/keep.qmd", extra=extra)
    assert sc.tests == set() and sc.pages == {"docs/keep.qmd"}


@pytest.mark.parametrize(
    "path", ["tests/test_gpu/test_new.py", "tests/gpu/test_x.py", "tests/data/x.json"]
)
def test_a_path_in_a_nested_tests_folder_selects_everything(path):
    assert scope(path).everything


def test_a_test_file_in_a_nested_folder_of_the_tree_selects_everything(tmp_path):
    sc, _ = fake_scope(tmp_path, "src/kiln/b.py", extra={"tests/sub/test_deep.py": "x = 1\n"})
    assert sc.everything and "tests/sub/test_deep.py" in sc.everything
