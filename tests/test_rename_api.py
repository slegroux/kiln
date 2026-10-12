"""The rename codemod (scripts/rename_api.py) on small fixture sources. No GPU: CI runs it."""

import importlib.util
import sys
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("libcst")

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "rename_api.py"


@pytest.fixture(scope="module")
def codemod():
    spec = importlib.util.spec_from_file_location("rename_api", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules["rename_api"] = module  # dataclasses look the module up by name
    spec.loader.exec_module(module)
    return module


def run(codemod, src):
    return codemod.rewrite_source(textwrap.dedent(src))


def test_is_kind_with_the_kind_keyword_is_left_alone(codemod):
    out = run(codemod, 'c = agents.is_kind(kind="prey", name="graze?")\n')
    assert out.code == 'c = agents.is_kind(kind="prey", name="graze?")\n'
    assert out.errors == []
    out = run(codemod, 'c = agents.is_kind("prey", name="graze?")\n')
    assert out.code == 'c = agents.is_kind("prey", name="graze?")\n'


def test_is_kind_with_only_the_old_keyword_becomes_positional(codemod):
    assert run(codemod, 'c = is_kind(name="prey")\n').code == 'c = is_kind("prey")\n'


def test_a_material_diffuse_is_not_a_field_diffuse(codemod):
    out = run(
        codemod,
        """
        material.diffuse = (1, 0, 0)
        food = agents.Field((8, 8), diffuse=2.0, regrow=0.1)
        food.diffuse = 3.0
        pond.diffuse = 1.0
        """,
    )
    assert "material.diffuse = (1, 0, 0)" in out.code
    assert "agents.Field((8, 8), diffusion=2.0, regrowth=0.1)" in out.code
    assert "food.diffusion = 3.0" in out.code
    assert "pond.diffuse = 1.0" in out.code  # ``pond`` is no hint: left, and noted
    assert any("pond.diffuse left as is" in n for n in out.notes)
    assert "field.diffusion" in run(codemod, "field.diffuse = 3.0\n").code


def test_field_renames_its_own_parameters_and_strings(codemod):
    out = run(
        codemod,
        """
        class Field:
            '''**diffuse** spreads it; ``diffuse`` and ``Field.regrow`` are rates.'''

            def __init__(self, diffuse=0.0):
                self.diffuse = diffuse

            @property
            def diffuse(self):
                return self._diffuse

            @diffuse.setter
            def diffuse(self, rate):
                self._diffuse = self._rate("diffuse", rate)
        """,
    )
    assert "**diffusion** spreads it; ``diffusion`` and ``Field.regrowth``" in out.code
    assert "def __init__(self, diffusion=0.0):" in out.code
    assert "self.diffusion = diffusion" in out.code
    assert "@diffusion.setter" in out.code
    assert 'self._rate("diffusion", rate)' in out.code
    assert "self._diffuse" in out.code  # the private attribute keeps its name
    assert out.errors == []


def test_exact_strings_of_ambiguous_names_are_left_alone(codemod):
    out = run(
        codemod,
        """
        shader.set_uniform("diffuse", 0.5)
        label = "Scroll"
        __all__ = ["Rectangle", "draw_circle"]
        """,
    )
    assert 'set_uniform("diffuse", 0.5)' in out.code
    assert 'label = "Scroll"' in out.code
    assert '__all__ = ["Rect", "circle"]' in out.code


def test_all_drops_removed_names_and_repeats(codemod):
    out = run(
        codemod,
        '__all__ = ["rotate_rad", "rotate_z_rad", "rotate_deg", "set_circle_resolution", "x"]\n',
    )
    assert out.code == '__all__ = ["rotate", "x"]\n'


def test_a_scope_collision_is_reported_and_the_file_not_rewritten(codemod):
    src = textwrap.dedent(
        """
        from kiln import draw_rectangle

        def panel(rect):
            draw_rectangle(*rect)
        """
    )
    out = codemod.rewrite_source(src)
    assert out.code == src
    assert not out.write
    assert any("draw_rectangle -> rect collides with a local rect" in e for e in out.errors)


def test_an_attribute_call_does_not_collide_with_a_local(codemod):
    out = run(codemod, "rect = (0, 0, 9, 9)\nkiln.draw_rectangle(*rect)\n")
    assert out.code == "rect = (0, 0, 9, 9)\nkiln.rect(*rect)\n"
    assert out.errors == []


def test_getattr_strings_naming_a_property_are_reported(codemod):
    out = run(codemod, 'tex = getattr(img, "get_texture")()\nok = hasattr(img, "is_allocated")\n')
    assert '"get_texture"' in out.code  # left as is: the call must be rewritten by hand
    assert '"is_allocated"' in out.code
    assert len(out.errors) == 2
    assert all("rewrite it by hand" in e for e in out.errors)


def test_hinted_receivers_match_whole_words(codemod):
    out = run(
        codemod,
        """
        upstream.setup()
        audio_stream.setup()
        kiln.SoundStream().setup(input_channels=1)
        mesh.set_attribute("age", a)
        self.vbo2.set_attribute("age", a)
        """,
    )
    assert "upstream.setup()" in out.code
    assert "audio_stream.open()" in out.code
    assert "kiln.SoundStream().open(input_channels=1)" in out.code
    assert 'mesh.set_attribute("age", a)' in out.code
    assert 'self.vbo2.upload_attribute("age", a)' in out.code
    assert any(n.startswith("2: upstream.setup left as is") for n in out.notes)


def test_a_collapsed_alias_is_deleted(codemod):
    out = run(
        codemod,
        """
        class Vbo:
            def set_attribute(self, name, data):
                pass

            set_attribute_data = set_attribute
        """,
    )
    assert "def upload_attribute(self, name, data):" in out.code
    assert "=" not in out.code


def test_removed_functions_go_and_merged_ones_are_reported(codemod):
    out = run(
        codemod,
        """
        import math

        def rotate_rad(radians):
            pass

        def rotate_z_rad(radians):
            rotate_rad(radians)

        def rotate_deg(degrees):
            rotate_rad(math.radians(degrees))

        def set_circle_resolution(n):
            pass
        """,
    )
    assert "def rotate_deg" not in out.code
    assert "set_circle_resolution" not in out.code
    assert out.code.count("def rotate(") == 2
    assert any("a second definition of rotate" in e for e in out.errors)


def test_imports_follow_moves_drops_and_degrees(codemod):
    out = run(
        codemod,
        """
        from kiln.graphics import rotate_deg, rotate_rad, set_circle_resolution
        from kiln.window import GlfwWindow
        from kiln import window as kiln_window
        """,
    )
    assert "from kiln.graphics import rotate\n" in out.code
    assert "from kiln._window import GlfwWindow" in out.code
    assert "from kiln import _window as kiln_window" in out.code


def test_a_keep_line_is_left_alone(codemod, tmp_path, capsys):
    src = 'if "drag_event" in vars(cls):  # rename_api: keep\n    draw_circle(1, 2, 3)\n'
    assert (
        run(codemod, src).code
        == 'if "drag_event" in vars(cls):  # rename_api: keep\n    circle(1, 2, 3)\n'
    )
    path = tmp_path / "keep.py"
    path.write_text(src)
    assert codemod.check([path]) == 1
    out = capsys.readouterr().out
    assert "keep.py:2: draw_circle" in out
    assert "drag_event" not in out


def test_a_syntax_error_is_reported_not_raised(codemod, tmp_path, capsys):
    bad = tmp_path / "bad.py"
    bad.write_text("def broken(:\n    draw_circle(1, 2, 3)\n")
    out = codemod.rewrite(bad)
    assert not out.write
    assert "does not parse" in out.errors[0]
    assert bad.read_text() == "def broken(:\n    draw_circle(1, 2, 3)\n"
    assert codemod.check([bad]) == 1
    assert "does not parse" in capsys.readouterr().out


def test_exclude_lists_are_keyed_by_class(codemod):
    text = textwrap.dedent(
        """\
        quartodoc:
          sections:
            - contents:
                - name: Vbo
                  exclude: [set_attribute, get_num_vertices]
                - name: Mesh
                  exclude: [set_attribute, get_num_vertices]
                - name: Other
                  exclude: [get_num_vertices]
        """
    )
    lines = [line.strip() for line in codemod.rewrite_quarto(text).splitlines()]
    assert lines[3:] == [
        "- name: Vbo",
        "exclude: [upload_attribute, vertex_count]",
        "- name: Mesh",
        "exclude: [set_attribute, vertex_count]",
        "- name: Other",
        "exclude: [get_num_vertices]",
    ]


def test_check_reports_what_rewrite_would_change(codemod, tmp_path, capsys):
    src = tmp_path / "old.py"
    src.write_text(
        'kiln.draw_circle(1, 2, 3)\nx = getattr(img, "get_texture")\n'
        '"""Example: kiln.rotate_deg(angle)."""\n'
    )
    assert codemod.check([src]) == 1
    out = capsys.readouterr().out
    assert "draw_circle" in out
    assert '"get_texture"' in out
    assert "rotate_deg (in prose)" in out


def test_main_rewrites_formats_and_is_idempotent(codemod, tmp_path, capsys):
    src = tmp_path / "sketch.py"
    src.write_text(
        textwrap.dedent(
            """\
            import kiln
            from kiln import TrueTypeFont, draw_circle


            def draw():
                kiln.rotate_deg(30)
                draw_circle(1, 2, 3)
                font = TrueTypeFont("a.ttf", 12)
                print(font.string_width("hi"), kiln.Key.ESC)
                kiln.set_circle_resolution(40)
            """
        )
    )
    assert codemod.main([str(src)]) == 0
    first = src.read_text()
    assert "import math" in first
    assert "kiln.rotate(math.radians(30))" in first
    assert "from kiln import Font, circle" in first
    assert 'font.text_width("hi"), kiln.Key.ESCAPE' in first
    assert "set_circle_resolution" not in first
    capsys.readouterr()
    assert codemod.main([str(src)]) == 0
    assert src.read_text() == first
    assert "0 files rewritten" in capsys.readouterr().out
    assert codemod.main(["--check", str(src)]) == 0
