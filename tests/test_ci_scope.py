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


# Test files no change to a kiln module selects, each with why: they read docs, scripts or the
# gate itself, or import only core modules. They run in every gate's windowless steps and whenever
# the table selects everything; a docs test also runs when the docs helper it reads changes.
# A new test file that uses no non-core module and is not listed here fails the test below, so
# whoever adds it either gives the table a use it can see or writes the reason here.
NO_MODULE_USE = {
    "tests/test_app_hooks.py": "only core: kiln and kiln.app",
    "tests/test_platform.py": "only core: kiln._window",
    "tests/test_changelog.py": "reads docs/naming.yml and the CHANGELOG",
    "tests/test_docs_budget.py": "walks the files under docs",
    "tests/test_docs_gallery.py": "reads docs/_site, which the docs step renders",
    "tests/test_docs_publish.py": "runs scripts/docs_publish.sh on a scratch tree",
    "tests/test_docs_showcase.py": "reads docs/_showcase.py",
    "tests/test_docs_themes.py": "reads docs/_themes.py and the docs menu",
    "tests/test_docs_video_frames.py": "reads docs helpers",
    "tests/test_showcase_coverage.py": "reads the docs showcase and the examples",
    "tests/test_meadow.py": "runs examples",
    "tests/test_mentions.py": "reads the repo's prose and docs for names",
    "tests/test_overload_gates.py": "imports only tests/_overload.py (a helper: everything)",
    "tests/test_p5_map.py": "runs scripts/check_p5_map.py",
    "tests/test_slow_report.py": "imports only tests/_slow_report.py (selected by its change)",
}


def test_every_test_file_is_selected_by_a_kiln_module_it_uses_or_is_listed_with_why():
    modules = set(GRAPH.tree.modules)
    unplaced = []
    for test in GRAPH.tests:
        used = sorted((GRAPH.deps[test] & modules) - GRAPH.core)
        if used:
            # a change to a module it uses really selects it (the table, not the graph, says so)
            path = GRAPH.tree.modules[used[0]]
            assert test in scope(path).tests, (test, path)
        elif test not in NO_MODULE_USE:
            unplaced.append(test)
    assert not unplaced, (
        f"{unplaced} use no non-core kiln module, so no change to src/kiln selects them: "
        "scripts/ci_scope.py cannot place them (add the import it cannot see, or list the file "
        "in NO_MODULE_USE with its reason)"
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
    sc, _ = fake_scope(tmp_path, "src/kiln/pkg/other.py", extra=extra)
    assert "tests/test_builds_a_name.py" in sc.tests  # f"kiln.pkg.{...}": every module under it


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
    picture = "docs/assets/images/haeckel-siphonophorae-59.jpg"
    assert files_of("full-gpu-slow", picture) >= {"tests/test_cutout.py"}  # names that picture
    assert "tests/test_texture.py" not in files_of("full-gpu-slow", picture)  # reads another one
    jar = "docs/assets/images/ming-jar-dragon.jpg"  # test_texture builds that path from pieces
    assert "tests/test_texture.py" in files_of("full-gpu-slow", jar)
    assert scope(picture).docs and scope(picture).everything is None
    # a picture nobody names yet is read by the test that names its folder
    assert "tests/test_cutout.py" in files_of("full-gpu-slow", "docs/assets/images/new.jpg")
    # build output and pages' renders select no test, nor does a file no test names
    assert files_of("full-gpu-slow", "docs/_freeze/tutorials/x/figure-html/a.png") == set()
    assert files_of("full-gpu-slow", "docs/brand-dark.scss") == set()
    assert files_of("full-gpu-slow", "docs/tutorials/media/some-render-1.mp4") == set()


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


def test_a_getattr_that_only_raises_leaves_a_package_a_facade_and_one_that_loads_does_not(tmp_path):
    assert {"kiln.agents", "kiln.sound", "kiln.gui"} <= GRAPH.tree.facades
    raising = (
        "from kiln.pkg.mod import thing\n\n\ndef __getattr__(name):\n    raise KeyError(name)\n"
    )
    loading = (
        "import importlib\nfrom kiln.pkg.mod import thing\n\n\n"
        'def __getattr__(name):\n    return importlib.import_module(f"kiln.pkg.{name}")\n'
    )
    for text, facade in ((raising, True), (loading, False)):
        root = make(tmp_path / str(facade), {**FAKE, "src/kiln/pkg/__init__.py": text})
        assert ("kiln.pkg" in ci_scope.build(root).tree.facades) is facade


# --- the direct tier -----------------------------------------------------------------------------
#
# The default gate runs only the tests that directly test the change (``--tier direct``); --full
# runs every test it can affect. The expected values are the rules in the module's "The direct
# tier": hand-written, from what the tests below say they use.

EXAMPLES_TEST = "tests/test_examples.py"
SMOKE_IDS = [
    f"{EXAMPLES_TEST}::test_example_draws_120_frames[26_chorus.py-Chorus]",
    f"{EXAMPLES_TEST}::test_example_draws_120_frames[27_paths.py-Paths]",
    f"{EXAMPLES_TEST}::test_example_draws_120_frames[28_flow_field.py-FlowFieldExample]",
    f"{EXAMPLES_TEST}::test_example_draws_120_frames[29_3d.py-Stage]",
    f"{EXAMPLES_TEST}::test_example_draws_120_frames[abyss.py-Abyss]",
    f"{EXAMPLES_TEST}::test_example_draws_120_frames[pilgrim.py-Pilgrim]",
    f"{EXAMPLES_TEST}::test_example_runs_120_frames_and_exits[09_gui.py]",
    f"{EXAMPLES_TEST}::test_example_runs_120_frames_and_exits[showcase.py]",
    f"{EXAMPLES_TEST}::test_protagonist_runs_120_frames_without_a_mind",
]
# The tests that run one example once and exit. A new example adds an id to the first two by
# joining their parametrize lists: the checks below go by these names, not by a fixed list.
ONE_RUN_TESTS = (
    f"{EXAMPLES_TEST}::test_example_draws_120_frames[",
    f"{EXAMPLES_TEST}::test_example_runs_120_frames_and_exits[",
    f"{EXAMPLES_TEST}::test_protagonist_runs_120_frames_without_a_mind",
)
DIRECT_STEPS = (*STEPS, "perf")
OTHER_SUBJECT_FILES = {
    "tests/test_notebook.py",
    "tests/test_docs_gallery.py",
    "tests/test_docs_still_frames.py",
    "tests/test_docs_render.py",
    "tests/test_docs_showcase.py",
    "tests/test_remixes.py",
    "tests/test_demo_track.py",
    EXAMPLES_TEST,
}


def dscope(*paths):
    return ci_scope.classify(GRAPH, list(paths), "direct")


def drows(*paths):
    """{step: (kind, files)} of the direct tier for the paths."""
    return {step: (kind, files) for step, kind, _, files in ci_scope.steps(GRAPH, dscope(*paths))}


def dfiles(*paths):
    """Every test file or node id the direct tier names, over all its steps."""
    return {f for _, files in drows(*paths).values() for f in files}


def covered(affected_files, name):
    """A direct selection (a file or a node id) is one the affected tier runs too."""
    return name in affected_files or name.split("::")[0] in affected_files


def test_a_renderer_change_runs_no_notebook_docs_or_behavioural_example_test_directly():
    path = "src/kiln/graphics/renderer.py"
    got = drows(path)
    files = set(got["full-gpu-slow"][1])
    # the tests that draw through the renderer (they call what draws through it, or import it)
    assert {"tests/test_fbo.py", "tests/test_stroke.py", "tests/test_circle.py"} <= files
    assert not files & OTHER_SUBJECT_FILES
    assert not [f for f in files if f.startswith(EXAMPLES_TEST) and not f.startswith(ONE_RUN_TESTS)]
    assert set(SMOKE_IDS) <= files  # every example the renderer reaches runs once and exits
    assert got["gpu-heavy"][0] == "mark"  # the one-run tests carry gpu_heavy
    assert got["docs"][0] == "reference"  # a src change builds the API reference alone
    assert "tests/test_sound_realtime.py" not in files
    assert scope(path).everything is None and dscope(path).everything is None
    # the affected tier (--full) runs all of them
    assert OTHER_SUBJECT_FILES & {"tests/test_notebook.py", EXAMPLES_TEST} <= scope(path).tests
    assert {"tests/test_docs_still_frames.py", "tests/test_docs_gallery.py"} <= scope(path).tests


def test_a_window_test_does_not_directly_test_a_gui_module_for_opening_a_window():
    # tests/test_stroke.py opens a window, which draws the gui layer; it never names a gui module
    assert "tests/test_stroke.py" in scope("src/kiln/gui/widgets.py").tests
    assert "tests/test_stroke.py" not in dscope("src/kiln/gui/widgets.py").direct


def test_a_sound_change_runs_the_audio_files_that_use_the_changed_module_and_not_the_others():
    got = drows("src/kiln/sound/drums.py")
    audio = set(got["full-audio"][1])
    # test_agents_voices counts the drum voices; the sequencer and realtime tests never name drums
    assert audio == {"tests/test_agents_voices.py"}
    assert {"tests/test_sound_sequencer.py", "tests/test_sound_realtime.py"} - audio
    assert audio < set(rows("src/kiln/sound/drums.py")["full-audio"][1])
    assert got["agents-slow"] == ("skip", [])
    assert got["docs"][0] == "reference"
    # effects are used by every sound test that plays a note: all the audio files
    eff = set(drows("src/kiln/sound/effects.py")["full-audio"][1])
    assert {"tests/test_sound_realtime.py", "tests/test_sound_player.py"} <= eff


def test_a_docs_page_change_runs_the_docs_chain_and_that_pages_still_frame_test_only():
    got = drows("docs/tutorials/ecosystems.qmd", "docs/_freeze/tutorials/ecosystems/x.json")
    assert got["docs"][0] == "all"
    assert got["full-gpu-slow"] == ("files", [f"{STILL}[tutorials/ecosystems.qmd]"])
    assert got["gpu-heavy"][0] == "mark"
    for step in ("full-audio", "agents-slow", "perf"):
        assert got[step] == ("skip", []), step
    assert drows("docs/tutorials/ecosystems.qmd") == got  # the _freeze file adds nothing


def test_a_docs_helper_change_runs_the_docs_chain_and_the_tests_that_name_the_helper():
    got = drows("docs/_render.py")
    assert got["docs"][0] == "all"
    assert {"tests/test_docs_render_order.py", "tests/test_docs_still_frames.py"} <= set(
        got["full-gpu-slow"][1]
    )
    assert "tests/test_stroke.py" not in got["full-gpu-slow"][1]


def test_an_example_change_runs_its_tests_and_its_one_run_test_but_builds_no_docs():
    got = drows("examples/09_gui.py")
    assert got["full-gpu-slow"][1] == [
        f"{EXAMPLES_TEST}::test_example_runs_120_frames_and_exits[09_gui.py]"
    ]
    assert got["docs"][0] == "skip"
    # an example without a runs-and-exits test gets the first test that loads it
    got = drows("examples/31_currents.py")
    assert got["full-gpu-slow"][1] == [
        f"{EXAMPLES_TEST}::test_currents_carry_the_motes_the_school_and_their_glaze"
    ]
    # and a test that names it only: test_meadow loads 23_ecosystem
    assert "tests/test_meadow.py" in dscope("examples/23_ecosystem.py").direct
    assert EXAMPLES_TEST in scope("examples/09_gui.py").tests  # --full runs the whole file


@pytest.mark.parametrize(
    "path",
    [
        "src/kiln/__init__.py",
        "src/kiln/app.py",
        "src/kiln/_state.py",
        "src/kiln/_window.py",
        "src/kiln/color.py",
        "src/kiln/utils.py",
    ],
)
def test_a_core_change_selects_everything_in_the_direct_tier_as_in_the_affected_one(path):
    # no narrower answer for the module every test goes through: the gate runs the full gate for it
    assert scope(path).everything and dscope(path).everything
    assert {
        step: kind for step, kind, _, _ in ci_scope.steps(GRAPH, dscope(path))
    } == dict.fromkeys(DIRECT_STEPS, "all")
    if path in ci_scope.DECLARED_CORE_PATHS:
        assert ci_scope.static_everything([path])  # on sight: no graph is built


def test_what_the_table_calls_core_is_what_the_gate_says_is_core():
    # color and utils are discovered (used by five or more units), the others declared
    core = {p for m, p in GRAPH.tree.modules.items() if m in GRAPH.core}
    assert core == {
        "src/kiln/__init__.py",
        "src/kiln/app.py",
        "src/kiln/_state.py",
        "src/kiln/_window.py",
        "src/kiln/color.py",
        "src/kiln/utils.py",
    }


def test_the_root_package_is_used_only_for_the_names_it_defines_or_serves():
    # kiln.circle is graphics', not kiln/__init__'s: the hub's own uses are only what it defines
    # or serves lazily (kiln.Synth), so the tests that use it themselves are few
    served = [t for t, own in GRAPH.direct.items() if "kiln" in own]
    assert served and "tests/test_circle.py" not in served


def test_a_changed_test_file_selects_itself_in_the_direct_tier():
    assert drows("tests/test_stroke.py")["full-gpu-slow"] == ("files", ["tests/test_stroke.py"])
    got = drows("tests/test_sound_realtime.py")
    assert got["full-audio"] == ("files", ["tests/test_sound_realtime.py"])
    assert drows("tests/test_math.py")["full-gpu-slow"][0] == "skip"
    perf = drows("tests/test_sound_budget.py")["perf"]  # a windowless file with perf tests
    assert perf == ("files", ["tests/test_sound_budget.py"])
    assert drows("tests/test_examples.py")["full-gpu-slow"][1] == [EXAMPLES_TEST]


@pytest.mark.parametrize(
    "path",
    [
        "scripts/ci_local.sh",
        "scripts/ci_scope.py",
        "tests/conftest.py",
        "tests/_slow_report.py",
        "pyproject.toml",
        "uv.lock",
        "something/new.txt",
        "src/kiln/brand_new.py",
    ],
)
def test_what_the_gate_cannot_place_is_everything_in_the_direct_tier_too(path):
    sc = dscope(path)
    assert sc.everything
    assert {step: kind for step, kind, _, _ in ci_scope.steps(GRAPH, sc)} == dict.fromkeys(
        DIRECT_STEPS, "all"
    )
    assert dscope().everything  # an empty diff


@pytest.mark.parametrize(
    "path",
    [
        "scripts/ci_local.sh",
        "scripts/ci_scope.py",
        "tests/conftest.py",
        "pyproject.toml",
        "uv.lock",
    ],
)
def test_the_gate_files_select_everything_in_the_direct_tier_without_reading_the_tree(path):
    # no graph is built (select would parse the whole repo: 2 s): the answer is on sight
    why = ci_scope.static_everything([path])
    assert why and path in why


def _every_input():
    modules = sorted(p for p in GRAPH.tree.modules.values())
    foreign = sorted(p for p in GRAPH.groups if p not in GRAPH.tree.modules.values())
    return modules + foreign + [f"{t}" for t in GRAPH.tests]


@pytest.mark.parametrize("path", _every_input())
def test_the_direct_selection_is_a_subset_of_the_affected_one(path):
    aff, direct = scope(path), dscope(path)
    if aff.everything:
        return  # everything contains it
    aff_rows = {s: files for s, _, _, files in ci_scope.steps(GRAPH, aff)}
    for step, kind, _, files in ci_scope.steps(GRAPH, direct):
        if step == "perf":
            continue  # the affected tier does not scope it: it runs whole
        for name in files:
            assert covered(aff_rows[step], name), (path, step, name)
        if kind == "mark":
            assert dict((s, k) for s, k, _, _ in ci_scope.steps(GRAPH, aff))[step] != "skip", step
    assert direct.direct <= aff.tests


def test_the_direct_tier_line_format_adds_the_reference_kind_and_node_ids(capsys, monkeypatch):
    monkeypatch.setattr(ci_scope, "build", lambda repo: GRAPH)
    monkeypatch.setattr(sys, "stdin", io.StringIO("examples/09_gui.py\nsrc/kiln/sound/drums.py\n"))
    assert ci_scope.main(["--paths-from", "-", "--tier", "direct", "--repo", str(ROOT)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert any(line.startswith("run   docs reference ") for line in lines)
    assert f"file  full-gpu-slow {SMOKE_IDS[6]}" in lines
    assert any(line.startswith("run   perf files ") for line in lines)
    monkeypatch.setattr(sys, "stdin", io.StringIO("tests/test_stroke.py\n"))
    ci_scope.main(["--paths-from", "-", "--repo", str(ROOT)])  # the default is the affected tier
    lines = capsys.readouterr().out.splitlines()
    assert not any(" perf" in line for line in lines)
    assert any(line.startswith("skip  docs ") for line in lines)


def test_the_one_run_tests_hold_the_known_ones_and_every_example_change_selects_a_test():
    examples = sorted(p for p in GRAPH.groups if re.fullmatch(r"examples/[^/]*\.py", p))
    assert examples
    smoke = {i for ids in GRAPH.smoke.values() for i in ids}
    assert set(SMOKE_IDS) <= smoke
    assert not [i for i in smoke if not i.startswith(ONE_RUN_TESTS)]
    for path in examples:  # a change under examples/ never selects nothing to run
        # a window test, or a windowless test that names it (the gate's windowless steps run those)
        assert dfiles(path) or dscope(path).direct, f"a change to {path} selects no test"


def test_a_path_glob_in_a_test_is_a_file_pattern_not_any_string_with_a_star():
    for glob in ("remix_*.py", "tutorials/*.qmd", "showcase-*.jpg", "media/*.gif"):
        assert ci_scope._is_path_glob(glob), glob
    for text in ("*", "**", "*.py", "*.qmd", "dt.*finite", "a * b", "\\*\\.nb\\[ic\\]", "x*"):
        assert not ci_scope._is_path_glob(text), text
    # so the sentences with a star in these test files no longer name every example
    for test in ("test_slow_report", "test_agents_class_errors", "test_sound_stamp"):
        assert not GRAPH.names[f"tests/{test}.py"], test


def test_an_example_helper_reaches_every_example_that_imports_it_and_the_tests_that_name_it():
    common = drows("examples/_common.py")["full-gpu-slow"][1]
    assert f"{EXAMPLES_TEST}::test_example_runs_120_frames_and_exits[09_gui.py]" in common
    assert f"{EXAMPLES_TEST}::test_example_runs_120_frames_and_exits[showcase.py]" in common
    assert "tests/test_remixes.py" in dfiles("examples/_kiln_touch.py")  # imports it by name
    assert "examples/_common.py" in GRAPH.deps["examples/09_gui.py"]


EXAMPLE_TREE = {
    "src/kiln/__init__.py": "",
    "examples/_common.py": "def run_example():\n    pass\n",
    "examples/a.py": "from _common import run_example\n",
    "examples/solo.py": "x = 1\n",
    "tests/test_examples.py": """
        import pytest

        @pytest.mark.parametrize("filename", ["a.py"])
        def test_example_runs_120_frames_and_exits(filename):
            pass
    """,
}


def test_a_changed_example_no_test_runs_selects_every_examples_one_run_test_and_says_so(tmp_path):
    graph = ci_scope.build(make(tmp_path, EXAMPLE_TREE))
    smoke = f"{EXAMPLES_TEST}::test_example_runs_120_frames_and_exits[a.py]"

    def row(path):
        sc = ci_scope.classify(graph, [path], "direct")
        return next(r for r in ci_scope.steps(graph, sc) if r[0] == "full-gpu-slow")

    assert row("examples/solo.py")[1] == "files" and row("examples/solo.py")[3] == [smoke]
    assert "no test runs solo.py" in row("examples/solo.py")[2]
    # an example with a one-run test of its own, and the helper it imports, say nothing of the kind
    assert row("examples/a.py")[3] == [smoke] and "no test runs" not in row("examples/a.py")[2]
    assert row("examples/_common.py")[3] == [smoke]  # a.py imports it
    assert "no test runs" not in row("examples/_common.py")[2]


def test_the_smoke_ids_are_the_ones_the_parametrize_of_each_test_gives(tmp_path):
    text = textwrap.dedent(
        """
        import pytest

        @pytest.mark.parametrize("filename", ["a.py", "b.py"])
        def test_example_runs_120_frames_and_exits(filename):
            pass

        @pytest.mark.parametrize("filename, cls", [("c.py", "C"), ("d.py", "D")])
        def test_example_draws_120_frames(filename, cls):
            pass

        def test_wide_runs_120_frames_without_a_mind():
            run("e.py")

        def test_c_behaves():
            load_example("c.py")

        def test_other_example_runs():
            load_example("f.py")
        """
    )
    smoke, first = ci_scope._example_tests(
        ci_scope.ast.parse(text), text, {"a.py", "b.py", "c.py", "d.py", "e.py", "f.py"}
    )
    prefix = f"{EXAMPLES_TEST}::"
    assert smoke == {
        "a.py": [prefix + "test_example_runs_120_frames_and_exits[a.py]"],
        "b.py": [prefix + "test_example_runs_120_frames_and_exits[b.py]"],
        "c.py": [prefix + "test_example_draws_120_frames[c.py-C]"],
        "d.py": [prefix + "test_example_draws_120_frames[d.py-D]"],
        "e.py": [prefix + "test_wide_runs_120_frames_without_a_mind"],
    }
    assert first["c.py"] == "test_example_draws_120_frames"  # the first test that names it
    assert first["f.py"] == "test_other_example_runs" and "f.py" not in smoke


def test_a_direct_test_uses_the_changed_module_itself_not_through_another_units_imports(tmp_path):
    extra = {
        "src/kiln/pkg/other.py": "from kiln import b\n\n\ndef more():\n    return b.b()\n",
        "tests/test_gpu_thing.py": """
            import pytest
            import kiln
            gpu = pytest.mark.gpu
            @gpu
            def test_it():
                assert kiln.thing() == 1
        """,
    }
    root = make(tmp_path, {**FAKE, **extra})
    graph = ci_scope.build(root)
    # b is used by a and c (other units) and by pkg.other
    sc = ci_scope.classify(graph, ["src/kiln/b.py"], "direct")
    assert sc.direct == {"tests/test_alias.py"}  # imports b by name
    aff = ci_scope.classify(graph, ["src/kiln/b.py"])
    assert {
        "tests/test_alias.py",
        "tests/test_a.py",
        "tests/test_c.py",
        "tests/test_more.py",
    } <= aff.tests
    assert sc.direct < aff.tests  # a and c reach it through another unit's imports
    # inside a unit: mod imports helper, so a test that calls kiln.thing exercises helper
    sc = ci_scope.classify(graph, ["src/kiln/pkg/helper.py"], "direct")
    assert {"tests/test_attr.py", "tests/test_from.py", "tests/test_gpu_thing.py"} <= sc.direct
    assert "tests/test_more.py" not in sc.direct  # pkg.other does not import helper
    # a window test uses the window code only in the affected tier
    window = {
        "src/kiln/_window.py": "from kiln.pkg import helper\n",
        "src/kiln/app.py": "import kiln\n",
    }
    root2 = make(tmp_path / "w", {**FAKE, **extra, **window})
    g2 = ci_scope.build(root2)
    assert "tests/test_gpu_thing.py" in ci_scope.classify(g2, ["src/kiln/pkg/helper.py"]).tests
    assert (
        "tests/test_gpu_thing.py"
        in ci_scope.classify(g2, ["src/kiln/pkg/helper.py"], "direct").direct
    )  # (it reaches helper itself, through mod: the unit's own import)
    assert (
        "tests/test_more.py"
        not in ci_scope.classify(g2, ["src/kiln/pkg/helper.py"], "direct").direct
    )


@pytest.mark.parametrize(
    "decorator",
    [
        '@pytest.mark.parametrize("f", ["a.py", "b.py"], ids=["one", "two"])',
        '@pytest.mark.parametrize("f", ["a.py", "b.py"], indirect=True)',
        '@pytest.mark.parametrize("f", ["a.py", pytest.param("b.py", id="b")])',
        '@pytest.mark.parametrize("f", [*EXAMPLES, "a.py"])',
        '@pytest.mark.parametrize("f", ["a.py", "a.py"])',  # pytest suffixes a repeated id
        '@pytest.mark.parametrize("f", ["a.py", "é.py"])',  # pytest escapes a non-ASCII id
        '@pytest.mark.parametrize("f", ["a.py", ""])',
        '@pytest.mark.parametrize("f, c", [("a.py", "A"), ("b.py",)])',  # a row of the wrong width
        '@pytest.mark.parametrize("f", [("a.py", "A"), ("b.py", "B")])',  # one name, tuple values
    ],
)
def test_a_parametrize_whose_ids_the_syntax_does_not_give_selects_the_whole_function(decorator):
    # a guessed id that pytest does not collect empties an xdist run (exit 5): the whole function
    # is always a valid node id
    text = (
        f"import pytest\n\n{decorator}\ndef test_example_runs_120_frames_and_exits(f):\n    pass\n"
    )
    smoke, _ = ci_scope._example_tests(ci_scope.ast.parse(text), text, {"a.py"})
    assert smoke == {"a.py": [f"{EXAMPLES_TEST}::test_example_runs_120_frames_and_exits"]}


def test_a_parametrize_of_plain_constants_gives_the_id_pytest_makes():
    text = (
        "import pytest\n\n"
        '@pytest.mark.parametrize("f, n", [("a.py", 1), ("b c.py", 22)])\n'
        "def test_example_runs_120_frames_and_exits(f, n):\n    pass\n"
    )
    smoke, _ = ci_scope._example_tests(ci_scope.ast.parse(text), text, {"a.py", "b c.py"})
    assert smoke["a.py"] == [f"{EXAMPLES_TEST}::test_example_runs_120_frames_and_exits[a.py-1]"]
    assert smoke["b c.py"] == [
        f"{EXAMPLES_TEST}::test_example_runs_120_frames_and_exits[b c.py-22]"
    ]


def _sample_diffs():
    import random

    pool = _every_input()
    rng = random.Random(7)  # the same diffs every run
    return [rng.sample(pool, rng.choice((2, 3, 5))) for _ in range(40)]


@pytest.mark.parametrize("paths", [_sample_diffs()], ids=["40 diffs of two to five paths"])
def test_the_direct_selection_is_a_subset_of_the_affected_one_for_diffs_of_several_paths(paths):
    for diff in paths:
        aff, direct = scope(*diff), dscope(*diff)
        assert bool(direct.everything) == bool(aff.everything), diff
        if aff.everything:
            continue
        aff_rows = {s: files for s, _, _, files in ci_scope.steps(GRAPH, aff)}
        for step, _, _, files in ci_scope.steps(GRAPH, direct):
            if step == "perf":
                continue
            for name in files:
                assert covered(aff_rows[step], name), (diff, step, name)
            if any(f.startswith(f"{EXAMPLES_TEST}::") for f in files):
                # a one-run test is only ever picked where the affected tier runs the whole file
                assert EXAMPLES_TEST in aff.tests, (diff, step)
        assert direct.direct <= aff.tests, diff


def test_a_file_name_is_found_as_a_name_not_as_the_tail_of_a_longer_one():
    assert ci_scope._mentions("showcase.py", 'load_example("showcase.py")')
    assert ci_scope._mentions("showcase.py", "examples/showcase.py")
    assert not ci_scope._mentions("showcase.py", 'load_example("3d_showcase.py")')
    assert not ci_scope._mentions("showcase.py", "my-showcase.py")


# --- a core file that only gained exports ---------------------------------------------------------

BASE_INIT = (
    '"""doc"""\nfrom a import x, y\nfrom b import z\n\n'
    '__all__ = ["x", "z"]\n\n\ndef f():\n    return 1\n'
)


@pytest.mark.parametrize(
    "new",
    [
        BASE_INIT.replace("from a import x, y", "from a import x, y, w"),
        BASE_INIT.replace('["x", "z"]', '["w", "x", "z"]'),
        BASE_INIT.replace("from b import z\n", "from b import z\nfrom c import n\n"),
        BASE_INIT.replace("from b import z\n", "from b import z\nimport os\n"),
        BASE_INIT.replace("from a import x, y", "from a import x, y, w").replace(
            '["x", "z"]', '["x", "z", "w"]'
        ),
        BASE_INIT + "# a comment\n",
    ],
)
def test_added_imports_and_all_names_are_exports_only(new):
    assert ci_scope.exports_only(BASE_INIT, new)


@pytest.mark.parametrize(
    "new",
    [
        BASE_INIT.replace("from a import x, y", "from a import x"),  # a name removed
        BASE_INIT.replace("from a import x, y\n", ""),  # an import removed
        BASE_INIT.replace('["x", "z"]', '["x"]'),  # an export removed
        BASE_INIT.replace('["x", "z"]', '["z", "x"]'),  # reordered
        BASE_INIT.replace("from a import x, y", "from a import x as xx, y"),  # a rename
        BASE_INIT.replace("return 1", "return 2"),  # a body changed
        BASE_INIT + "\n\ndef g():\n    return 2\n",  # a function added
        BASE_INIT + "VALUE = 3\n",  # a statement of another kind
        BASE_INIT.replace('"""doc"""', '"""other doc"""'),  # the docstring
        BASE_INIT.replace("def f", "def __getattr__(name):\n    return name\n\n\ndef f"),  # logic
        BASE_INIT + "if True:\n    import os\n",  # an import that is not at the top level
        BASE_INIT.replace("from a import x, y\n", "from a import x, y\nfrom d import *\n"),
        "def broken(:\n",  # does not parse
    ],
)
def test_anything_else_in_a_core_file_is_not_exports_only(new):
    assert not ci_scope.exports_only(BASE_INIT, new)
    assert not ci_scope.exports_only(
        "def broken(:\n", BASE_INIT
    )  # nor from a file that did not parse


def test_all_that_was_not_a_plain_list_or_is_gone_is_not_exports_only():
    assert not ci_scope.exports_only(BASE_INIT, BASE_INIT.replace('__all__ = ["x", "z"]\n', ""))
    assert not ci_scope.exports_only(BASE_INIT.replace('__all__ = ["x", "z"]\n', ""), BASE_INIT)
    computed = BASE_INIT.replace('["x", "z"]', '["x"] + ["z"]')
    assert not ci_scope.exports_only(computed, computed.replace('["x"]', '["x", "w"]'))


def test_a_core_file_that_only_gained_exports_is_scoped_as_an_ordinary_change():
    path = "src/kiln/__init__.py"
    assert ci_scope.static_everything([path])  # no exports: core on sight, as always
    assert ci_scope.static_everything([path], frozenset()) == f"{path} is core (every test uses it)"
    assert ci_scope.static_everything([path], frozenset({path})) is None
    for tier in ("affected", "direct"):
        plain = ci_scope.classify(GRAPH, [path], tier)
        assert plain.everything and not plain.exports
        exports = ci_scope.classify(GRAPH, [path], tier, frozenset({path}))
        assert not exports.everything and exports.exports == [path]
    # the exemption is only for the file named: another core change in the same diff still wins
    both = ci_scope.classify(GRAPH, [path, "src/kiln/app.py"], "direct", frozenset({path}))
    assert both.everything
    # and it renders as a group line the gate script reads and ignores
    lines = ci_scope.render(GRAPH, ci_scope.classify(GRAPH, [path], "direct", frozenset({path})))
    assert lines[0].startswith("all no") and f"group exports-only {path}" in lines


def test_exports_of_reads_the_base_and_the_new_copies(tmp_path):
    path = "src/kiln/__init__.py"
    base, new = tmp_path / "base", tmp_path / "new"
    for root, text in ((base, BASE_INIT), (new, BASE_INIT.replace("x, y", "x, y, w"))):
        (root / "src/kiln").mkdir(parents=True)
        (root / path).write_text(text)
    assert ci_scope.exports_of([path], new, base) == {path}
    assert ci_scope.exports_of([path], new, None) == frozenset()  # no base: no exemption
    (new / path).write_text(BASE_INIT.replace("x, y", "x"))
    assert ci_scope.exports_of([path], new, base) == frozenset()  # a removal
    (new / path).unlink()
    assert ci_scope.exports_of([path], new, base) == frozenset()  # deleted
    assert ci_scope.exports_of(["docs/a.qmd", "src/kiln/data.json"], new, base) == frozenset()


# --- a source file whose code did not change ------------------------------------------------------

CODE = (
    '"""doc"""\nX = "a string"\n\n\nclass A:\n    """doc"""\n\n'
    '    def f(self):\n        """doc"""\n        return 1\n'
)


@pytest.mark.parametrize(
    "new",
    [
        CODE.replace('"""doc"""', '"""other"""'),
        CODE.replace('    """doc"""\n\n    def', "    def"),  # a docstring removed
        CODE.replace("return 1", "return 1  # why"),
        CODE.replace("return 1", "return (\n            1\n        )"),
        CODE,
    ],
)
def test_comments_docstrings_and_layout_are_text_only(new):
    assert ci_scope.text_only(CODE, new)


@pytest.mark.parametrize(
    "new",
    [
        CODE.replace("return 1", "return 2"),
        CODE.replace('"a string"', '"another"'),  # a string that is not a docstring
        CODE.replace("def f(self)", "def f(self, x=1)"),
        CODE.replace("class A", "@d\nclass A"),
        CODE + "import os\n",
        "def broken(:\n",
    ],
)
def test_any_change_of_code_is_not_text_only(new):
    assert not ci_scope.text_only(CODE, new)
    assert not ci_scope.text_only("def broken(:\n", CODE)


def test_a_core_file_with_new_docstrings_selects_the_api_reference_and_no_test(tmp_path):
    for path in ("src/kiln/utils.py", "src/kiln/app.py", "src/kiln/graphics/renderer.py"):
        text = frozenset({path})
        assert ci_scope.static_everything([path], text) is None
        for tier in ("affected", "direct"):
            sc = ci_scope.classify(GRAPH, [path], tier, frozenset(), text)
            got = {step: kind for step, kind, _, _ in ci_scope.steps(GRAPH, sc)}
            assert got.pop("docs") == ("reference" if tier == "direct" else "all")
            assert set(got.values()) == {"skip"}, got
            assert f"group text-only {path}" in ci_scope.render(GRAPH, sc)
        # only for the file named: another core change beside it still selects everything
        both = ci_scope.classify(GRAPH, [path, "src/kiln/_state.py"], "direct", frozenset(), text)
        assert both.everything
    # as main reads it: the base commit's copy against the checkout's
    path = "src/kiln/utils.py"
    (tmp_path / "src/kiln").mkdir(parents=True)
    now = (ROOT / path).read_text()
    (tmp_path / path).write_text("# an older comment\n" + now)
    assert ci_scope.text_of([path], ROOT, tmp_path) == {path}
    (tmp_path / path).write_text(now + "OLD = 1\n")
    assert ci_scope.text_of([path], ROOT, tmp_path) == frozenset()
    assert ci_scope.text_of([path], ROOT, None) == frozenset()
