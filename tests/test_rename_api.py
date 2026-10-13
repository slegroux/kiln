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
    assert 'shader["diffuse"] = 0.5' in out.code  # the string stays (2b-6 made it a key)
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
    assert 'mesh.attributes["age"] = a' in out.code  # a Mesh's: 2b-6's subscription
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
    # ``kiln.window`` is the live object since slice 2b-2, not the module
    assert "from kiln import window as kiln_window" in out.code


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
        "exclude: [attributes, vertex_count]",  # 2b-6: Mesh.set_attribute is a view
        "- name: Other",
        "exclude: [get_num_vertices]",
    ]


def test_reference_entries_move_to_the_new_names(codemod):
    text = textwrap.dedent(
        """\
        quartodoc:
          sections:
            - contents:
                - draw_circle
                - get_mouse_x
                - get_mouse_y
                - set_circle_resolution
                - name: TrueTypeFont
                - push_matrix
                - testing.unchanged_name
        """
    )
    lines = [line.strip() for line in codemod.rewrite_quarto(text).splitlines()]
    assert lines[3:] == [
        "- circle",
        "- mouse",  # one entry per live object
        "- name: Font",
        "- transform",
        "- testing.unchanged_name",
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


# --- slice 2b-2: live state on objects -------------------------------------------------------


def test_a_getter_call_becomes_an_attribute(codemod):
    out = run(
        codemod,
        """
        from kiln import utils

        x = kiln.get_mouse_x() + kiln.get_previous_mouse_y()
        n = kiln.get_frame_num()
        w, h = kiln.get_window_size()
        t = utils.get_elapsed_time()
        ms = kiln.get_elapsed_time_millis()
        """,
    )
    assert "x = kiln.mouse.x + kiln.mouse.previous_y" in out.code
    assert "n = kiln.clock.frame" in out.code
    assert "w, h = kiln.window.size" in out.code
    assert "t = utils.clock.time" in out.code
    assert "ms = int(kiln.clock.time * 1000)" in out.code
    assert out.errors == []


def test_a_getter_on_another_receiver_is_left_alone(codemod):
    src = "size = glfw.get_window_size(handle)\nglfw.set_window_title(handle, 't')\n"
    assert run(codemod, src).code == src


def test_pressed_getters_become_membership(codemod):
    out = run(
        codemod,
        """
        held = kiln.get_key_pressed(Key.LEFT) and kiln.get_key_pressed()
        any_button = kiln.get_mouse_pressed()
        count = kiln.get_mouse_pressed(MouseButton.RIGHT) + 1
        lamp("space", kiln.get_key_pressed(Key.SPACE))
        """,
    )
    assert "held = Key.LEFT in kiln.keys and kiln.keys.pressed" in out.code
    assert "any_button = kiln.mouse.pressed" in out.code
    assert "count = (MouseButton.RIGHT in kiln.mouse.buttons) + 1" in out.code
    assert 'lamp("space", Key.SPACE in kiln.keys)' in out.code


def test_a_setter_statement_becomes_an_assignment(codemod):
    out = run(
        codemod,
        """
        kiln.set_window_title("t")
        kiln.set_frame_rate(fps=30)
        kiln.set_background_color(10, 20, 30)
        kiln.set_background_color(*CLAY)
        kiln.toggle_fullscreen()
        kiln.set_sound_volume(0.5)
        """,
    )
    assert 'kiln.window.title = "t"' in out.code
    assert "kiln.clock.target_fps = 30" in out.code
    assert "kiln.window.background = (10, 20, 30)" in out.code
    assert "kiln.window.background = CLAY" in out.code
    assert "kiln.window.fullscreen = not kiln.window.fullscreen" in out.code
    assert "kiln.master.volume = 0.5" in out.code
    assert out.errors == []


def test_a_setter_inside_an_expression_is_a_hand_fix(codemod):
    out = run(codemod, "cb = lambda: kiln.set_fullscreen(True)\n")
    assert out.code == "cb = lambda: kiln.set_fullscreen(True)\n"
    assert any("not a statement" in e for e in out.errors)


def test_functions_become_methods_and_references_follow(codemod):
    out = run(
        codemod,
        """
        for dt in kiln.fixed_steps(60):
            pass
        kiln.reset_elapsed_time_counter()
        gui.graph("fps", kiln.get_frame_rate, 0, 120)
        gui.button("reset", kiln.reset_elapsed_time_counter)
        """,
    )
    assert "for dt in kiln.clock.fixed_steps(60):" in out.code
    assert "kiln.clock.reset()" in out.code
    assert 'gui.graph("fps", lambda: kiln.clock.fps, 0, 120)' in out.code
    assert 'gui.button("reset", kiln.clock.reset)' in out.code


def test_sound_readings_move_to_master_and_mic(codemod):
    out = run(
        codemod,
        """
        a = kiln.get_spectrum(n_bands=32)
        b = kiln.get_level("input")
        c = kiln.get_waveform(256, source="output")
        d = kiln.get_level(self.source)
        v = kiln.get_sound_volume()
        """,
    )
    assert "a = kiln.master.spectrum(bands=32)" in out.code
    assert "b = kiln.mic.level()" in out.code
    assert "c = kiln.master.waveform(256)" in out.code
    assert "d = kiln.get_level(self.source)" in out.code  # picked at run time: by hand
    assert "v = kiln.master.volume" in out.code
    assert any("picks its source at run time" in e for e in out.errors)


def test_bare_imports_from_kiln_follow(codemod):
    out = run(
        codemod,
        """
        from kiln import circle, get_frame_num, get_mouse_x, get_mouse_y, set_window_title

        x, y = get_mouse_x(), get_mouse_y()
        set_window_title(str(get_frame_num()))
        """,
    )
    assert "from kiln import circle, clock, mouse, window" in out.code
    assert "x, y = mouse.x, mouse.y" in out.code
    assert "window.title = str(clock.frame)" in out.code


def test_app_mouse_attributes_become_kiln_mouse(codemod):
    out = run(
        codemod,
        """
        import kiln


        class Sketch(kiln.App):
            def draw(self):
                kiln.circle(self.mouse_x, self.mouse_y, 5)


        class Window:
            def move(self):
                return self.mouse_x
        """,
    )
    assert "kiln.circle(kiln.mouse.x, kiln.mouse.y, 5)" in out.code
    assert "return self.mouse_x" in out.code  # not an App: its own attribute


def test_live_names_in_prose(codemod):
    out = run(
        codemod,
        '''
        def f():
            """Call ``kiln.set_background_auto(False)``, read ``kiln.get_frame_num()``,
            step with ``kiln.clock.fixed_steps`` or ``kiln.fixed_steps(60)``, test
            ``kiln.get_key_pressed(Key.SHIFT)`` and ``glfw.get_window_size``."""
        ''',
    )
    assert "``kiln.window.auto_clear = False``" in out.code
    assert "``kiln.clock.frame``" in out.code
    assert "``kiln.clock.fixed_steps`` or ``kiln.clock.fixed_steps(60)``" in out.code
    assert "``Key.SHIFT in kiln.keys``" in out.code
    assert "``glfw.get_window_size``" in out.code


def test_a_string_naming_a_live_function_is_a_hand_fix(codemod):
    out = run(codemod, 'mock.patch.object(kiln, "get_elapsed_time", lambda: 1.0)\n')
    assert any("get_elapsed_time" in e for e in out.errors)


def test_live_rewrites_are_idempotent(codemod):
    src = textwrap.dedent(
        '''
        import kiln
        from kiln import mouse

        for dt in kiln.clock.fixed_steps(60):
            kiln.window.title = str(kiln.clock.frame)
        x = mouse.x if Key.LEFT in kiln.keys else kiln.master.level()
        """``kiln.clock.fixed_steps`` and ``kiln.window.auto_clear = False``."""
        '''
    )
    out = codemod.rewrite_source(src)
    assert out.code == src
    assert out.errors == []


# --- slice 2b-2 review fixes ------------------------------------------------------------------


def test_a_gray_and_alpha_background_becomes_a_pair(codemod):
    # ``window.background`` reads a 2-tuple as (gray, alpha), as set_background_color did
    out = run(
        codemod,
        """
        kiln.set_background_color(128, 100)
        kiln.set_background_color(128, a=100)
        """,
    )
    assert out.code.count("kiln.window.background = (128, 100)") == 2
    assert out.errors == []


def test_a_setter_in_a_one_line_suite_becomes_an_assignment(codemod):
    out = run(
        codemod,
        """
        if x: kiln.set_frame_rate(60)
        if y: kiln.toggle_fullscreen(); kiln.set_window_title("t")
        """,
    )
    assert "if x: kiln.clock.target_fps = 60" in out.code
    assert (
        "if y: kiln.window.fullscreen = not kiln.window.fullscreen; "
        'kiln.window.title = "t"' in out.code
    )
    assert out.errors == []


def test_membership_keeps_its_precedence(codemod):
    out = run(
        codemod,
        """
        x = -kiln.get_key_pressed(Key.UP)
        if not kiln.get_key_pressed(Key.UP):
            pass
        n += kiln.get_key_pressed(27)
        a = kiln.get_key_pressed(ord("a")) or kiln.get_mouse_pressed(kiln.MouseButton.LEFT)
        """,
    )
    assert "x = -(Key.UP in kiln.keys)" in out.code
    assert "if not Key.UP in kiln.keys:" in out.code  # ruff E713 makes it ``not in``
    assert "n += (27 in kiln.keys)" in out.code
    assert 'a = ord("a") in kiln.keys or kiln.MouseButton.LEFT in kiln.mouse.buttons' in out.code
    assert out.errors == []
    compile(out.code, "fixture", "exec")


def test_a_pressed_argument_that_may_be_none_is_a_hand_fix(codemod):
    # None meant "any": only a literal key or button becomes membership, and None the attribute
    src = textwrap.dedent(
        """
        a = kiln.get_mouse_pressed(button)
        b = kiln.get_key_pressed(K.UP if up else K.DOWN)
        """
    )
    out = codemod.rewrite_source(src)
    assert out.code == src
    assert len(out.errors) == 2 and all("None there meant any" in e for e in out.errors)
    assert run(codemod, "a = kiln.get_mouse_pressed(None)\n").code == "a = kiln.mouse.pressed\n"


def test_a_bare_input_reading_imports_mic(codemod):
    out = run(
        codemod,
        """
        from kiln import get_level, get_spectrum

        v = get_level(source="input")
        s = get_spectrum(8)
        """,
    )
    assert "v = mic.level()" in out.code and "s = master.spectrum(8)" in out.code
    assert "mic" in out.code.split("\n\n")[0] and "master" in out.code.split("\n\n")[0]
    assert out.errors == []
    compile(out.code, "fixture", "exec")


def test_an_aliased_live_import_is_reported_and_kept(codemod):
    src = "from kiln import get_mouse_x as mx\n\nx = mx()\n"
    out = codemod.rewrite_source(src)
    assert out.code == src
    assert any("import mouse and rewrite the calls by hand" in e for e in out.errors)


def test_a_local_that_shadows_the_object_is_reported(codemod):
    src = "from kiln import get_key_pressed\n\nkeys = []\nif get_key_pressed(1):\n    pass\n"
    out = codemod.rewrite_source(src)
    assert out.code == src and not out.write
    assert any("collides with a local keys" in e for e in out.errors)


def test_a_receiver_holds_the_objects_only_when_bound_from_kiln(codemod):
    out = run(
        codemod,
        """
        import kiln as k
        from kiln import utils
        from mypkg import events

        w = utils.get_width()
        x = k.get_mouse_x()
        y = events.get_mouse_y()
        l = sound.get_level()
        """,
    )
    assert "w = utils.window.width" in out.code
    assert "x = k.mouse.x" in out.code
    assert "y = events.get_mouse_y()" in out.code
    assert "l = sound.get_level()" in out.code
    assert out.errors == []


def test_old_homes_and_star_imports_are_hand_fixes(codemod, tmp_path, capsys):
    src = textwrap.dedent(
        """
        import kiln.sound.stream as st
        from kiln import *
        from kiln.sound import analysis

        l = analysis.get_level()
        st.set_sound_volume(0.5)
        x = get_mouse_x()
        """
    )
    out = codemod.rewrite_source(src)
    assert out.code == src
    assert any("analysis.get_level is gone: use kiln.master.level" in e for e in out.errors)
    assert any("st.set_sound_volume is gone: use kiln.master.volume" in e for e in out.errors)
    assert any("from kiln import *" in e for e in out.errors)
    path = tmp_path / "old.py"
    path.write_text(src)
    assert codemod.check([path]) == 1
    found = capsys.readouterr().out
    assert "get_level" in found and "set_sound_volume" in found
    assert "get_mouse_x (from kiln import *)" in found


def test_app_mouse_stores_are_reported_and_subclasses_followed(codemod):
    out = run(
        codemod,
        """
        import kiln
        from other import App as OtherApp


        class A(kiln.App):
            def setup(self):
                self.mouse_x = 3


        class B(A):
            def draw(self):
                print(self.mouse_y)


        class C(OtherApp):
            def draw(self):
                print(self.mouse_y)


        def f(app):
            return app.mouse_x
        """,
    )
    assert "self.mouse_x = 3" in out.code
    assert "print(kiln.mouse.y)" in out.code  # B subclasses an App of the file
    assert "print(self.mouse_y)" in out.code  # not known to be an App: a note
    assert "return app.mouse_x" in out.code
    assert any("self.mouse_x is assigned in an App" in e for e in out.errors)
    assert any("app.mouse_x reads App.mouse_x" in e for e in out.errors)
    assert any("if C subclasses kiln.App" in n for n in out.notes)


def test_monkeypatching_an_old_name_is_reported_and_kept(codemod):
    src = "import kiln\n\nkiln.get_elapsed_time = lambda: 0.0\ndel kiln.get_frame_num\n"
    out = codemod.rewrite_source(src)
    assert out.code == src
    assert len(out.errors) == 2 and all("a monkeypatch?" in e for e in out.errors)


def test_check_flags_prose_on_a_module_and_the_old_window_module(codemod, tmp_path, capsys):
    path = tmp_path / "old.py"
    path.write_text(
        'from kiln import window\n\nw = window.GlfwWindow\n"""Use kiln.utils.get_width() here."""\n'
    )
    assert codemod.check([path]) == 1
    found = capsys.readouterr().out
    assert "window.GlfwWindow (the old module)" in found
    assert "get_width (in prose, on a module)" in found
    assert any("kiln._window" in e for e in codemod.rewrite_source(path.read_text()).errors)


# --- slice 2b-3: scopes become ``with`` blocks ----------------------------------------------


def test_a_push_pop_pair_becomes_a_with_block(codemod):
    out = run(
        codemod,
        """
        def draw():
            # the panel
            kiln.push_matrix()  # save
            kiln.translate(x, y)
            kiln.rect(0, 0, 10, 10)
            kiln.pop_matrix()
            kiln.circle(0, 0, 5)
        """,
    )
    assert out.errors == []
    assert out.code == textwrap.dedent(
        """
        def draw():
            # the panel
            with kiln.transform():  # save
                kiln.translate(x, y)
                kiln.rect(0, 0, 10, 10)
            kiln.circle(0, 0, 5)
        """
    )


def test_nested_pairs_nest_and_adjacent_ones_share_a_with(codemod):
    out = run(
        codemod,
        """
        kiln.push_matrix()
        kiln.push_style()
        kiln.translate(1, 2)
        kiln.push_matrix()
        kiln.rotate(1)
        kiln.pop_matrix()
        kiln.pop_style()
        kiln.pop_matrix()
        """,
    )
    assert out.errors == []
    assert out.code == textwrap.dedent(
        """
        with kiln.transform(), kiln.style():
            kiln.translate(1, 2)
            with kiln.transform():
                kiln.rotate(1)
        """
    )


def test_a_pair_inside_a_loop_inside_a_pair_folds_both(codemod):
    out = run(
        codemod,
        """
        kiln.push_matrix()
        kiln.translate(215, 100)
        for i in range(8):
            kiln.push_matrix()
            kiln.rotate(i)
            kiln.pop_matrix()
        kiln.pop_matrix()
        """,
    )
    assert out.errors == []
    assert out.code == textwrap.dedent(
        """
        with kiln.transform():
            kiln.translate(215, 100)
            for i in range(8):
                with kiln.transform():
                    kiln.rotate(i)
        """
    )


def test_shape_takes_the_closing_calls_close(codemod):
    out = run(
        codemod,
        """
        kiln.begin_shape()
        kiln.vertex(0, 0)
        kiln.end_shape(True)
        kiln.begin_shape()
        kiln.vertex(0, 0)
        kiln.end_shape(close=closed)
        kiln.begin_shape()
        kiln.end_shape()
        """,
    )
    assert out.errors == []
    assert out.code == textwrap.dedent(
        """
        with kiln.shape(close=True):
            kiln.vertex(0, 0)
        with kiln.shape(close=closed):
            kiln.vertex(0, 0)
        with kiln.shape():
            pass
        """
    )


def test_fbo_shader_and_texture_pairs_become_with_the_object(codemod):
    out = run(
        codemod,
        """
        self.fbo.begin()
        shader.begin()
        kiln.circle(1, 1, 1)
        shader.end()
        self.fbo.end()
        img.bind()
        mesh.draw()
        img.unbind()
        """,
    )
    assert out.errors == []
    assert out.code == textwrap.dedent(
        """
        with self.fbo, shader:
            kiln.circle(1, 1, 1)
        with img:
            mesh.draw()
        """
    )


def test_an_early_return_loses_its_pop_and_an_else_path_ends_the_block(codemod):
    out = run(
        codemod,
        """
        def draw(self):
            kiln.push_matrix()
            if self.hidden:
                kiln.pop_matrix()
                return
            for p in self.points:
                if p is None:
                    kiln.pop_matrix()
                    raise ValueError
            kiln.circle(0, 0, 1)
            kiln.pop_matrix()

        def other(self):
            kiln.push_style()
            if self.a:
                kiln.fill(255)
                kiln.pop_style()
            else:
                kiln.pop_style()
            kiln.circle(0, 0, 1)
        """,
    )
    assert out.errors == []
    assert out.code == textwrap.dedent(
        """
        def draw(self):
            with kiln.transform():
                if self.hidden:
                    return
                for p in self.points:
                    if p is None:
                        raise ValueError
                kiln.circle(0, 0, 1)

        def other(self):
            with kiln.style():
                if self.a:
                    kiln.fill(255)
                else:
                    pass
            kiln.circle(0, 0, 1)
        """
    )


@pytest.mark.parametrize(
    "src",
    [
        # unbalanced
        "kiln.push_matrix()\nkiln.circle(0, 0, 1)\n",
        # a conditional push
        "if a:\n    kiln.push_matrix()\nkiln.circle(0, 0, 1)\nkiln.pop_matrix()\n",
        # a pop in a finally
        "kiln.push_style()\ntry:\n    draw()\nfinally:\n    kiln.pop_style()\n",
        # a scope spanning methods
        "class A:\n    def update(self):\n        self.fbo.begin()\n\n"
        "    def draw(self):\n        self.fbo.end()\n",
        # a nested pop that no jump follows
        "kiln.push_matrix()\nif a:\n    kiln.pop_matrix()\nkiln.pop_matrix()\n",
        # crossed scopes
        "kiln.push_matrix()\nkiln.push_style()\nkiln.pop_matrix()\nkiln.pop_style()\n",
        # an if without an else
        "kiln.push_matrix()\nif a:\n    kiln.pop_matrix()\n",
    ],
)
def test_scopes_it_cannot_fold_are_hand_fixes(codemod, src):
    out = run(codemod, src)
    assert out.errors, src
    assert "with " not in out.code  # nothing folded
    assert out.write


def test_a_break_out_of_a_loop_inside_the_scope_is_a_hand_fix(codemod):
    src = """
    kiln.push_matrix()
    for p in points:
        kiln.pop_matrix()
        break
    kiln.pop_matrix()
    """
    assert run(codemod, src).errors
    ok = run(
        codemod,
        "for p in ps:\n    push_matrix()\n    if p:\n        pop_matrix()\n"
        "        continue\n    pop_matrix()\n",
    )
    assert ok.errors == []


def test_bare_scope_imports_follow_and_set_style_is_style(codemod):
    out = run(
        codemod,
        """
        from kiln.graphics import pop_matrix, pop_style, push_matrix, push_style, set_style

        def draw(s):
            push_style()
            push_matrix()
            set_style(s)
            pop_matrix()
            pop_style()

        __all__ = ["push_matrix", "pop_matrix", "set_style", "push_style"]
        """,
    )
    assert out.errors == []
    assert "from kiln.graphics import transform, style\n" in out.code  # ruff sorts it
    assert "    with style(), transform():\n        style(s)\n" in out.code
    assert '__all__ = ["transform", "style"]' in out.code


def test_a_bare_scope_name_a_local_binds_is_not_rewritten(codemod):
    out = run(
        codemod,
        """
        from kiln import begin_shape, end_shape

        def draw(shape):
            begin_shape()
            end_shape()
        """,
    )
    assert out.write is False
    assert any("collides with a local shape" in e for e in out.errors)


def test_the_codemod_folds_once(codemod):
    src = "kiln.push_matrix()\nkiln.rotate(1)\nkiln.pop_matrix()\n"
    once = run(codemod, src).code
    assert run(codemod, once).code == once


def test_check_flags_old_scope_calls_and_definitions(codemod, tmp_path, capsys):
    f = tmp_path / "a.py"
    f.write_text("kiln.push_style()\nfbo.end()\n\nclass Fbo:\n    def begin(self):\n        pass\n")
    assert codemod.check([f]) == 1
    out = capsys.readouterr().out
    assert "a.py:1: push_style" in out
    assert "a.py:2: fbo.end()" in out
    assert "a.py:5: Fbo.begin" in out


def test_a_list_of_name_strings_is_read_like_all(codemod, tmp_path, capsys):
    """A coverage test's exemption list: ambiguous names are renamed there, as in ``__all__``."""
    src = """
    elsewhere = {"Rectangle": "the shapes page", "flee": "examples/16"}
    skip = {"Scroll", "draw_circle"}
    label = "Scroll"
    """
    out = run(codemod, src)
    assert 'elsewhere = {"Rect": "the shapes page", "flee": "examples/16"}' in out.code
    assert 'skip = {"MouseScroll", "circle"}' in out.code
    assert 'label = "Scroll"' in out.code
    f = tmp_path / "a.py"
    f.write_text(textwrap.dedent(src))
    assert codemod.check([f]) == 1
    found = capsys.readouterr().out
    assert "a.py:2: Rectangle" in found and "a.py:3: Scroll" in found
    assert "a.py:4:" not in found


def test_the_style_and_shape_modules_moved_to_private_names(codemod, tmp_path, capsys):
    """``kiln.graphics.style`` and ``shape`` are the scope functions; their modules went private."""
    src = """
    from kiln.graphics.style import BlendMode, Style
    from kiln.graphics.shape import vertex
    from kiln.graphics import shape, style
    """
    out = run(codemod, src)
    assert "from kiln.graphics._style import Blend, Style\n" in out.code
    assert "from kiln.graphics._shape import vertex\n" in out.code
    assert "from kiln.graphics import shape, style\n" in out.code  # the functions: left alone
    assert out.errors == []
    f = tmp_path / "a.py"
    f.write_text(textwrap.dedent(src))
    assert codemod.check([f]) == 1
    found = capsys.readouterr().out
    assert "a.py:2: kiln.graphics.style" in found and "a.py:3: kiln.graphics.shape" in found
    assert "a.py:4:" not in found


def test_only_kiln_receivers_fold_and_others_are_notes(codemod):
    """A database's ``begin``/``end`` or pyglet's ``bind``/``unbind`` is not a Kiln scope."""
    out = run(
        codemod,
        """
        def f(conn, tx):
            conn.begin()
            conn.execute("x")
            conn.end()
            self.framebuffer.bind()
            clear()
            self.framebuffer.unbind()
            if ok:
                tx.end()
            else:
                tx.end()

        class A:
            def update(self):
                self.timer.end()
        """,
    )
    assert out.errors == []  # an unpaired non-Kiln ``.end()`` is not a hand fix
    assert "with " not in out.code
    assert any("conn.begin() left as is" in n and "Fbo or Shader" in n for n in out.notes)
    assert any("self.framebuffer.bind() left as is" in n for n in out.notes)
    assert any("self.timer.end() left as is" in n for n in out.notes)


def test_receivers_constructed_from_kiln_fold_whatever_their_name(codemod):
    out = run(
        codemod,
        """
        import kiln
        from kiln import Shader

        class A(kiln.App):
            def setup(self):
                self.trails = kiln.Fbo(64, 64)
                self.blur = Shader(fragment=SRC)

            def draw(self):
                self.trails.begin()
                self.blur.begin()
                kiln.circle(1, 1, 1)
                self.blur.end()
                self.trails.end()
                self.trails.texture.bind()
                mesh.draw()
                self.trails.texture.unbind()
        """,
    )
    assert out.errors == []
    assert "        with self.trails, self.blur:\n            kiln.circle(1, 1, 1)\n" in out.code
    assert "        with self.trails.texture:\n            mesh.draw()\n" in out.code


def test_a_keep_comment_stops_the_fold(codemod):
    src = """
    import kiln
    def draw():
        kiln.push_matrix()  # rename_api: keep
        kiln.translate(1, 2)
        kiln.pop_matrix()  # rename_api: keep
    """
    out = run(codemod, src)
    assert out.code == textwrap.dedent(src)
    assert out.errors == []


@pytest.mark.parametrize(
    "jump",
    [
        "return self.draw_footer()",  # evaluated inside the scope after the fold
        "return kiln.current_style()",
        'raise ValueError(f"bad {x}")',
    ],
)
def test_a_closing_call_before_a_computed_jump_is_a_hand_fix(codemod, jump):
    src = (
        "def draw(self):\n    kiln.push_style()\n    kiln.fill()\n    if self.done:\n"
        f"        kiln.pop_style()\n        {jump}\n    kiln.pop_style()\n"
    )
    out = run(codemod, src)
    assert out.errors and "with " not in out.code
    assert any("computed value" in e for e in out.errors)


def test_simple_jump_values_still_fold(codemod):
    src = (
        "def draw(self, x):\n    kiln.push_matrix()\n    if x:\n        kiln.pop_matrix()\n"
        "        return (x, -1, 'a')\n    kiln.pop_matrix()\n"
    )
    out = run(codemod, src)
    assert out.errors == []
    folded = "    with kiln.transform():\n        if x:\n            return (x, -1, 'a')\n"
    assert folded in out.code


def test_a_closing_call_inside_a_try_with_a_finally_is_a_hand_fix(codemod):
    out = run(
        codemod,
        """
        def d():
            kiln.push_matrix()
            try:
                if x:
                    kiln.pop_matrix()
                    return
            finally:
                cleanup()
            kiln.pop_matrix()
        """,
    )
    assert out.errors and "with " not in out.code
    ok = run(
        codemod,
        """
        def d():
            kiln.push_matrix()
            try:
                if x:
                    kiln.pop_matrix()
                    return
            except KeyError:
                pass
            kiln.pop_matrix()
        """,
    )
    assert ok.errors == [] and "with kiln.transform():" in ok.code


def test_a_subscript_receiver_is_not_paired(codemod):
    out = run(
        codemod,
        """
        fbos[i].begin()
        i += 1
        fbos[i].end()
        """,
    )
    assert "with " not in out.code
    assert len(out.errors) == 2
    assert all("not a name or an attribute chain" in e for e in out.errors)


def test_ui_labels_are_not_a_list_of_names(codemod, tmp_path, capsys):
    src = """
    labels = ["Scroll", "Rectangle", "Pan"]
    modes = {"Rectangle": draw_rect}
    exported = ["Rectangle", "circle"]
    exempt_here = ["Scroll"]
    """
    out = run(codemod, src)
    assert 'labels = ["Scroll", "Rectangle", "Pan"]' in out.code
    assert 'modes = {"Rectangle": draw_rect}' in out.code
    assert 'exported = ["Rect", "circle"]' in out.code  # it holds another Kiln name
    assert 'exempt_here = ["MouseScroll"]' in out.code  # its target names a name list
    assert sum("left as is (its collection is not a list" in n for n in out.notes) == 3
    f = tmp_path / "a.py"
    f.write_text(textwrap.dedent(src))
    assert codemod.check([f]) == 1
    found = capsys.readouterr().out
    assert "a.py:2:" not in found and "a.py:3:" not in found
    assert "a.py:4: Rectangle" in found and "a.py:5: Scroll" in found


def test_hinted_members_on_constructed_receivers_are_renamed_and_hard_hits(
    codemod, tmp_path, capsys
):
    src = """
    import kiln

    s = kiln.SoundStream()
    s.setup()
    """
    assert "s.open()" in run(codemod, src).code
    f = tmp_path / "a.py"
    f.write_text(textwrap.dedent(src))
    assert codemod.check([f]) == 1
    assert "a.py:5: SoundStream.setup" in capsys.readouterr().out


def test_check_prints_unknown_receivers_as_notes_and_strict_counts_them(codemod, tmp_path, capsys):
    f = tmp_path / "a.py"
    f.write_text(
        textwrap.dedent(
            """
            import kiln

            class A(kiln.App):
                def setup(self):
                    super().setup()
                    self.setup()

            class B:
                def go(self):
                    self.setup()

            mesh = kiln.Mesh()
            mesh.set_attribute("a", data)
            other.set_attribute("a", data)
            conn.begin()
            self.timer.end()
            """
        )
    )
    assert codemod.check([f]) == 0
    out = capsys.readouterr().out
    assert "a.py:6:" not in out and "a.py:7:" not in out  # App.setup on self/super
    assert "a.py:11: note: self.setup" in out
    assert "a.py:14:" not in out  # a resolved Mesh is known not to be a Vbo
    assert "a.py:15: note: other.set_attribute" in out
    assert "a.py:16: note: conn.begin()" in out and "a.py:17: note: self.timer.end()" in out
    assert "0 old names, 4 notes" in out
    assert codemod.check([f], strict=True) == 1


def test_check_flags_a_bare_scope_statement(codemod, tmp_path, capsys):
    f = tmp_path / "a.py"
    f.write_text(
        textwrap.dedent(
            """
            import kiln
            from kiln import shape

            kiln.transform()
            shape(close=True)
            kiln.style()
            kiln.style(s)
            kiln.style(fill=None)
            with kiln.transform(), kiln.style():
                pass
            t = kiln.transform()
            """
        )
    )
    assert codemod.check([f]) == 1
    out = capsys.readouterr().out
    assert "a.py:5: kiln.transform() as a statement does nothing" in out
    assert "a.py:6: shape(close=True) as a statement" in out
    assert "a.py:7: kiln.style() as a statement" in out
    assert "3 old names" in out


# --- slice 2b-4: the colour model ------------------------------------------------------------


def colours(codemod, body):
    """Runs the codemod on ``body`` inside an App's draw, after ``import kiln``."""
    src = "import kiln\n\n\ndef draw(self):\n" + textwrap.indent(textwrap.dedent(body), "    ")
    return codemod.rewrite_source(src)


def body_of(out):
    return textwrap.dedent(out.code.split("def draw(self):\n", 1)[1])


def test_set_color_becomes_fill_by_default(codemod):
    out = colours(codemod, "kiln.set_color(255, 0, 0)\nkiln.circle(1, 2, 3)\n")
    assert body_of(out) == "kiln.fill(255, 0, 0)\nkiln.circle(1, 2, 3)\n"
    assert out.errors == []


def test_set_color_after_no_fill_becomes_stroke_and_fill_comes_back(codemod):
    out = colours(
        codemod,
        """
        kiln.no_fill()
        kiln.set_color(255, 0, 0)
        kiln.circle(1, 2, 3)
        kiln.fill()
        kiln.rect(0, 0, 4, 4)
        """,
    )
    assert body_of(out) == textwrap.dedent(
        """
        kiln.fill(None)
        kiln.stroke(255, 0, 0)
        kiln.circle(1, 2, 3)
        kiln.fill(255, 0, 0)
        kiln.stroke(None)
        kiln.rect(0, 0, 4, 4)
        """
    )
    assert any("under no_fill -> stroke" in n for n in out.notes)


def test_no_fill_outlines_in_the_last_colour(codemod):
    out = colours(codemod, "kiln.set_color(9)\nkiln.no_fill()\nkiln.circle(1, 2, 3)\n")
    assert body_of(out) == "kiln.fill(9)\nkiln.fill(None)\nkiln.stroke(9)\nkiln.circle(1, 2, 3)\n"


def test_no_fill_with_a_colour_from_elsewhere_is_a_hand_fix(codemod):
    out = colours(codemod, "kiln.no_fill()\nkiln.circle(1, 2, 3)\n")
    assert body_of(out) == "kiln.fill(None)\nkiln.circle(1, 2, 3)\n"
    assert any("colour set elsewhere" in e for e in out.errors)


def test_set_color_before_an_object_draw_becomes_tint(codemod):
    out = colours(codemod, "kiln.set_color(255, 128)\nself.img.draw(0, 0)\n")
    assert body_of(out) == "kiln.tint(255, 128)\nself.img.draw(0, 0)\n"
    # a Mesh built in place counts as an object, and an upload in between draws nothing
    out = colours(codemod, "kiln.set_color(9)\nmesh.upload_colors(c)\nkiln.Mesh(v).draw()\n")
    assert body_of(out) == "kiln.tint(9)\nmesh.upload_colors(c)\nkiln.Mesh(v).draw()\n"


def test_an_object_then_shapes_gets_fill_and_tint(codemod):
    out = colours(codemod, "kiln.set_color(9)\nself.fbo.draw(0, 0)\nkiln.circle(1, 2, 3)\n")
    assert body_of(out) == "kiln.fill(9)\nkiln.tint(9)\nself.fbo.draw(0, 0)\nkiln.circle(1, 2, 3)\n"


def test_the_rest_of_the_setters(codemod):
    out = colours(
        codemod,
        """
        kiln.set_line_width(3)
        kiln.set_hex_color(0xCCCCCC)
        kiln.set_hex_color(0x102030, 100)
        kiln.set_stroke_color(0, 0, 255)
        kiln.no_stroke()
        kiln.circle(1, 2, 3)
        """,
    )
    assert body_of(out) == textwrap.dedent(
        """
        kiln.stroke(width=3)
        kiln.fill("#cccccc")
        kiln.fill("#102030", 100)
        kiln.stroke(0, 0, 255)
        kiln.stroke(None)
        kiln.circle(1, 2, 3)
        """
    )


def test_bitmap_strings_become_text(codemod):
    out = colours(
        codemod,
        """
        kiln.set_color(255)
        kiln.draw_bitmap_string("hi", 4, 20)
        kiln.draw_bitmap_string("big", 4, 40, 2)
        kiln.draw_bitmap_string_highlight("box", 4, 60)
        kiln.draw_bitmap_string_highlight("box", 4, 80, kiln.Color.WHITE, kiln.Color.BLACK)
        font.draw_string("ttf", 4, 90)
        """,
    )
    assert body_of(out) == textwrap.dedent(
        """
        kiln.fill(255)
        kiln.text("hi", 4, 20)
        kiln.text("big", 4, 40, scale=2)
        with kiln.style(fill="white"):
            kiln.text("box", 4, 60, background="black")
        with kiln.style(fill=kiln.Color.BLACK):
            kiln.text("box", 4, 80, background=kiln.Color.WHITE)
        kiln.text("ttf", 4, 90, font=font)
        """
    )


def test_text_under_no_fill_keeps_its_colour(codemod):
    out = colours(
        codemod, 'kiln.no_fill()\nkiln.set_color(0)\nkiln.draw_bitmap_string("a", 1, 2)\n'
    )
    assert "\n" + body_of(out) == textwrap.dedent(
        """
        kiln.fill(None)
        kiln.stroke(0)
        with kiln.style(fill=0):
            kiln.text("a", 1, 2)
        """
    )
    assert any("text under no_fill" in n for n in out.notes)


def test_branches_that_disagree_make_the_fill_state_unknown(codemod):
    out = colours(
        codemod,
        """
        if self.outline:
            kiln.no_fill()
        kiln.set_color(5)
        kiln.circle(1, 2, 3)
        """,
    )
    # unknown: the default form, fill(c)
    assert "kiln.fill(5)" in out.code


def test_a_style_scope_restores_the_tracked_state(codemod):
    out = colours(
        codemod,
        """
        with kiln.style():
            kiln.no_fill()
        kiln.set_color(5)
        kiln.circle(1, 2, 3)
        """,
    )
    assert body_of(out).endswith("kiln.fill(5)\nkiln.circle(1, 2, 3)\n")


def test_bare_imports_follow_and_a_local_named_text_is_a_hand_fix(codemod):
    out = codemod.rewrite_source(
        "from kiln import circle, no_fill, set_color\n\n\n"
        "def draw():\n    set_color(1)\n    no_fill()\n    circle(1, 2, 3)\n"
    )
    assert "from kiln import circle, fill, stroke" in out.code
    assert "set_color" not in out.code and "no_fill" not in out.code
    out = codemod.rewrite_source(
        "from kiln import draw_bitmap_string\n\n\n"
        "def draw(text):\n    draw_bitmap_string(text, 1, 2)\n"
    )
    assert any("local named text" in e for e in out.errors)


def test_old_style_keywords_and_computed_hex_are_hand_fixes(codemod):
    out = colours(codemod, "kiln.style(color=(1, 2, 3))\nkiln.set_hex_color(h)\n")
    assert any("style(color=" in e for e in out.errors)
    assert any("set_hex_color with a computed value" in e for e in out.errors)


def test_color_getters_become_properties_and_twins_take_the_plain_names(codemod):
    out = run(codemod, "h = c.get_hue()\nx = c.get_hex()\nd = a.get_lerped(b, 0.5)\n")
    assert out.code == "h = c.hue\nx = c.hex\nd = a.lerp(b, 0.5)\n"


def test_check_flags_the_colour_leftovers(codemod, tmp_path, capsys):
    f = tmp_path / "a.py"
    f.write_text(
        "import kiln\n\nkiln.fill()\nkiln.set_color(1)\nc.set_hue(3)\nc.invert()\n"
        "kiln.Style(color=(1, 2, 3))\n"
    )
    assert codemod.check([f], strict=True) == 1
    out = capsys.readouterr().out
    for flagged in (
        "fill() (it takes",
        "set_color",
        "set_hue()",
        "c.invert() as a statement",
        "style(color=)",
    ):
        assert flagged in out.replace("Style(color=)", "style(color=)"), flagged


def test_tint_holds_for_every_object_draw_of_a_run(codemod):
    # M1: shapes first, then an object: the object still took the old one colour
    out = colours(
        codemod,
        """
        kiln.set_color(255, 0, 0, 128)
        self.img.draw(0, 0)
        kiln.set_color(255)
        kiln.circle(1, 1, 1)
        self.img2.draw(0, 0)
        """,
    )
    assert body_of(out) == textwrap.dedent(
        """
        kiln.tint(255, 0, 0, 128)
        self.img.draw(0, 0)
        kiln.fill(255)
        kiln.tint(255)
        kiln.circle(1, 1, 1)
        self.img2.draw(0, 0)
        """
    )


def test_fill_left_off_by_another_function_notes_each_set_color_that_fills(codemod):
    # M2: setup's no_fill holds in draw, so the old set_color outlined there
    out = codemod.rewrite_source(
        "import kiln\n\n\ndef setup():\n    kiln.no_fill()\n\n\n"
        "def draw():\n    kiln.set_color(0, 255, 0)\n    kiln.circle(1, 2, 3)\n"
    )
    assert "kiln.fill(0, 255, 0)" in out.code
    assert any(
        e.startswith("9: set_color -> fill(c), but fill may be off") and "setup()" in e
        for e in out.notes
    )
    # the end of draw holds for the next frame; a fill decision before any draw is no note
    out = colours(
        codemod,
        """
        kiln.set_color(255)
        kiln.circle(1, 2, 3)
        kiln.set_color(9)
        kiln.no_fill()
        kiln.rect(0, 0, 4, 4)
        """,
    )
    carried = [e for e in out.notes if "fill may be off" in e]
    assert len(carried) == 1 and carried[0].startswith("6: ") and "draw()" in carried[0]
    # no function leaves fill off; a class's methods do not carry into another class
    out = colours(codemod, "kiln.no_fill()\nkiln.set_color(1)\nkiln.circle(1, 2, 3)\nkiln.fill()\n")
    assert not any("fill may be off" in n for n in out.notes)
    out = codemod.rewrite_source(
        "import kiln\n\n\nclass A:\n    def setup(self):\n        kiln.no_fill()\n\n\n"
        "class B:\n    def draw(self):\n        kiln.set_color(1)\n        kiln.circle(1, 2, 3)\n"
    )
    assert not any("fill may be off" in n for n in out.notes)


def test_the_object_hint_skips_the_files_own_classes_and_unknown_draws_get_a_note(
    codemod, tmp_path, capsys
):
    # M3: ``grid`` hints an object, but the file builds it from its own class
    src = (
        "import kiln\n\n\nclass Grid:\n    def draw(self):\n        kiln.circle(1, 2, 3)\n\n\n"
        "grid = Grid()\n\n\ndef draw():\n    kiln.set_color(255, 0, 0)\n    grid.draw()\n"
        "    self.bloom.draw(0, 0)\n"
    )
    out = codemod.rewrite_source(src)
    assert "kiln.fill(255, 0, 0)\n    grid.draw()" in out.code and "tint" not in out.code
    assert any(
        n.startswith("13: set_color before self.bloom.draw()") and "needs tint(c)" in n
        for n in out.notes
    )
    assert not any("grid.draw" in n for n in out.notes)
    f = tmp_path / "a.py"
    f.write_text(out.code)
    assert codemod.check([f]) == 0
    printed = capsys.readouterr().out
    assert "a.py:15: note: self.bloom.draw() after fill(c)" in printed
    assert "grid.draw" not in printed


def test_bitmap_string_keywords(codemod):
    # M4 and m1: ``text=`` becomes the positional ``s``; unknown keywords are hand fixes
    out = colours(
        codemod,
        """
        kiln.draw_bitmap_string_highlight(text="hi", x=1, y=2)
        kiln.draw_bitmap_string(text="a", x=1, y=2, scale=2)
        kiln.draw_bitmap_string("b", 1, 2, 3)
        kiln.draw_bitmap_string(txt="c", x=1, y=2)
        kiln.draw_bitmap_string_highlight("d", 1, 2, colour=0)
        """,
    )
    assert body_of(out) == textwrap.dedent(
        """
        with kiln.style(fill="white"):
            kiln.text("hi", 1, 2, background="black")
        kiln.text("a", x=1, y=2, scale=2)
        kiln.text("b", 1, 2, scale=3)
        kiln.draw_bitmap_string(txt="c", x=1, y=2)
        kiln.draw_bitmap_string_highlight("d", 1, 2, colour=0)
        """
    )
    assert any(e.startswith("9: draw_bitmap_string(...) with txt") for e in out.errors)
    assert any(
        e.startswith("10: draw_bitmap_string_highlight(...) with colour") for e in out.errors
    )


def test_colour_calls_in_match_cases_are_rewritten_and_in_lambdas_are_hand_fixes(codemod):
    # m2
    out = colours(
        codemod,
        """
        match mode:
            case 1:
                kiln.set_color(255, 0, 0)
            case _:
                kiln.set_color(0)
        kiln.circle(1, 1, 1)
        f = lambda: kiln.set_color(1)
        """,
    )
    assert "case 1:\n        kiln.fill(255, 0, 0)\n    case _:\n        kiln.fill(0)" in body_of(
        out
    )
    assert any(e.startswith("12: set_color(...) inside a lambda") for e in out.errors)


def test_bare_color_methods_assign_on_a_known_color_else_a_hand_fix(codemod, tmp_path, capsys):
    # m3
    out = codemod.rewrite_source(
        "import kiln\n\nc = kiln.Color(10, 20, 30)\nc.lerp(kiln.Color.RED, 0.5)\nc.invert()\n"
        "other.clamp()\n"
    )
    assert "c = c.lerp(kiln.Color.RED, 0.5)\nc = c.invert()\nother.clamp()\n" in out.code
    assert any(e.startswith("6: other.clamp() as a statement") for e in out.errors)
    f = tmp_path / "a.py"
    f.write_text("import kiln\n\nc = kiln.Color(1, 2, 3)\nc.invert()\nother.clamp()\n")
    assert codemod.check([f]) == 1
    printed = capsys.readouterr().out
    assert "a.py:4: c.invert() as a statement" in printed
    assert "a.py:5: note: other.clamp() as a statement" in printed


def test_check_flags_old_style_attributes_and_a_positional_style(codemod, tmp_path, capsys):
    # m4: counted on a known Style, notes elsewhere
    f = tmp_path / "a.py"
    f.write_text(
        "import kiln\n\nw = kiln.current_style().line_width\ns = kiln.Style(fill=None)\n"
        "b = s.blend_mode\nx = thing.stroke_color\ny = agent.color\nz = st.color\n"
        "kiln.style(kiln.Style((255, 0, 0), False, 2))\n"
    )
    assert codemod.check([f]) == 1
    printed = capsys.readouterr().out
    assert "a.py:3: Style.line_width (now .stroke_width)" in printed
    assert "a.py:5: Style.blend_mode (now .blend)" in printed
    assert "a.py:6: note: thing.stroke_color (Style.stroke_color is now .stroke" in printed
    assert "agent.color" not in printed
    assert "a.py:8: note: st.color" in printed
    assert "a.py:9: Style(...) with positional arguments" in printed
    assert "3 old names" in printed


# --- slice 2b-5: blend(), StrEnum modes, run() keywords -------------------------------------


def test_the_mode_enums_are_renamed_and_disabled_says_replace(codemod):
    out = run(
        codemod,
        """
        import kiln
        from kiln import BlendMode, PolyWindingMode

        kiln.enable_blend_mode(BlendMode.ADD)
        kiln.enable_blend_mode(kiln.BlendMode.DISABLED)
        kiln.winding(PolyWindingMode.NONZERO)
        modes = [BlendMode.DISABLED, BlendMode.SCREEN]
        # BlendMode.DISABLED writes as is; see enable_blend_mode
        """,
    )
    assert "from kiln import Blend, Winding" in out.code
    assert "kiln.blend(Blend.ADD)\n" in out.code
    assert "kiln.blend(kiln.Blend.REPLACE)\n" in out.code
    assert "kiln.winding(Winding.NONZERO)\n" in out.code
    assert "modes = [Blend.REPLACE, Blend.SCREEN]" in out.code
    assert "# Blend.REPLACE writes as is; see blend\n" in out.code
    assert out.errors == []


def test_the_blend_switches_become_blend_calls(codemod):
    out = run(
        codemod,
        """
        import kiln

        kiln.enable_alpha_blending()
        kiln.disable_alpha_blending()
        kiln.disable_blend_mode()
        mode = kiln.get_rect_mode()
        db.disable_blend_mode()
        \"\"\"Same as ``disable_blend_mode()``; ``get_rect_mode()`` reads it.\"\"\"
        """,
    )
    assert "kiln.blend(kiln.Blend.ALPHA)\nkiln.blend(kiln.Blend.REPLACE)\n" in out.code
    assert "kiln.blend(kiln.Blend.REPLACE)\nmode = kiln.current_style().rect_mode\n" in out.code
    assert "db.disable_blend_mode()" in out.code  # not a Kiln receiver
    assert "Same as ``blend(Blend.REPLACE)``; ``current_style().rect_mode`` reads it." in out.code


def test_the_blend_switches_use_a_bare_blend_when_the_file_imports_it(codemod):
    out = run(
        codemod,
        "import kiln\nfrom kiln import BlendMode\n\nkiln.disable_alpha_blending()\n"
        "kiln.enable_blend_mode(BlendMode.ADD)\n",
    )
    assert "kiln.blend(Blend.REPLACE)\nkiln.blend(Blend.ADD)\n" in out.code


def test_bare_or_odd_blend_switches_are_hand_fixes(codemod):
    out = run(
        codemod,
        "import kiln\nfrom kiln import enable_alpha_blending\n\nenable_alpha_blending()\n"
        "kiln.disable_blend_mode(1)\n",
    )
    assert "enable_alpha_blending()" in out.code
    assert any(e.startswith("4: enable_alpha_blending() is imported bare") for e in out.errors)
    assert any(e.startswith("5: disable_blend_mode() takes no arguments") for e in out.errors)


def test_check_flags_the_old_mode_names(codemod, tmp_path, capsys):
    f = tmp_path / "a.py"
    f.write_text(
        "import kiln\n\nkiln.disable_alpha_blending()\nm = kiln.get_rect_mode()\n"
        "b = kiln.Blend.DISABLED\nw = kiln.PolyWindingMode.ODD\n"
    )
    assert codemod.check([f]) == 1
    printed = capsys.readouterr().out
    for line, name in ((3, "disable_alpha_blending"), (4, "get_rect_mode")):
        assert f"a.py:{line}: {name}" in printed
    assert "a.py:5: Blend.DISABLED" in printed
    assert "a.py:6: PolyWindingMode" in printed


def test_setup_setters_that_run_takes_are_noted_and_left(codemod):
    src = """
    import kiln

    class A(kiln.App):
        def setup(self):
            kiln.window.title = "t"
            kiln.clock.target_fps = 60
            if True:
                kiln.window.vsync = False
    """
    assert codemod.rewrite_source(textwrap.dedent(src)).notes == []  # opt-in
    out = codemod.rewrite_source(textwrap.dedent(src), suggest_run=True)
    assert out.code == textwrap.dedent(src)
    assert any(n.startswith("6: kiln.window.title = ... in setup could be") for n in out.notes)
    assert any("kiln.run(..., fps=...)" in n for n in out.notes)
    assert not any(n.startswith("9:") for n in out.notes)  # only the top of setup


def test_run_notes_need_an_app_a_kiln_receiver_and_a_value_without_self(codemod):
    src = """
    import kiln
    from kiln import window

    class Tool:
        def setup(self):
            kiln.window.title = "not an app"

    class A(kiln.App):
        def setup(self):
            clock.target_fps = 30
            window.title = self.name
            window.vsync = False
    """
    out = codemod.rewrite_source(textwrap.dedent(src), suggest_run=True)
    assert [n.split(":")[0] for n in out.notes] == ["13"]
    assert "window.vsync = ... in setup could be kiln.run(..., vsync=...)" in out.notes[0]


def test_enable_blend_mode_is_renamed_only_on_a_kiln_receiver(codemod):
    out = run(
        codemod,
        """
        import kiln
        from kiln import BlendMode

        kiln.enable_blend_mode(BlendMode.ADD)
        kiln.enable_blend_mode(mode=BlendMode.SCREEN)
        db.enable_blend_mode(3)

        class Layer:
            def enable_blend_mode(self, m):
                self.enable_blend_mode(m)
        """,
    )
    assert "kiln.blend(Blend.ADD)\nkiln.blend(mode=Blend.SCREEN)\n" in out.code
    assert "db.enable_blend_mode(3)" in out.code
    assert "def enable_blend_mode(self, m):\n        self.enable_blend_mode(m)" in out.code
    assert out.errors == []


def test_a_bare_enable_blend_mode_is_a_hand_fix(codemod):
    out = run(codemod, "from kiln import enable_blend_mode\n\nenable_blend_mode(2)\n")
    assert any(e.startswith("3: enable_blend_mode() is imported bare") for e in out.errors)


def test_another_packages_blend_mode_is_left_alone(codemod, tmp_path, capsys):
    src = """
    import kiln
    import skia
    from skia import BlendMode as SkBlend
    from other import BlendMode

    a = skia.BlendMode.kSrcOver
    b = BlendMode.DISABLED
    c = kiln.BlendMode.ADD
    # a BlendMode in prose stays; `kiln.BlendMode` is renamed
    """
    out = run(codemod, src)
    assert "a = skia.BlendMode.kSrcOver\n" in out.code
    assert "b = BlendMode.DISABLED\n" in out.code
    assert "c = kiln.Blend.ADD\n" in out.code
    assert "# a BlendMode in prose stays; `kiln.Blend` is renamed" in out.code
    f = tmp_path / "a.py"
    f.write_text(out.code)
    assert codemod.check([f]) == 0
    capsys.readouterr()


def test_check_flags_the_old_int_modes(codemod, tmp_path, capsys):
    f = tmp_path / "a.py"
    f.write_text(
        "import kiln\nfrom kiln import Blend, rect_mode\n\n"
        "rect_mode(1)\n"
        "kiln.blend(2)\n"
        "same = kiln.current_style().blend == 0\n"
        "w = kiln.Winding(1)\n"
        "tex.set_texture_min_mag_filter(0x2601)\n"
        "n = int(Blend.ADD)\n"
        "kiln.style(rect_mode=1)\n"
        "ok = (kiln.blend('add'), db.blend(2), x.count == 0)\n"
    )
    assert codemod.check([f]) == 1
    printed = capsys.readouterr().out
    for line in range(4, 11):
        assert f"a.py:{line}: " in printed, line
    assert "a.py:11:" not in printed


# --- slice 2b-6: call shapes -------------------------------------------------------------------


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("kiln.draw_ellipse(55, 20, 36, 21)", "kiln.ellipse(55, 20, 18, 10.5)"),
        ("kiln.draw_ellipse(x, y, 2 * rx, ry * 2)", "kiln.ellipse(x, y, rx, ry)"),
        ("kiln.draw_ellipse(x, y, 0.3 * w, h / 4)", "kiln.ellipse(x, y, 0.15 * w, h / 8)"),
        ("kiln.draw_ellipse(x, y, w, h + 1)", "kiln.ellipse(x, y, w / 2, (h + 1) / 2)"),
        ("kiln.draw_ellipse(x, y, -4, f(w))", "kiln.ellipse(x, y, -2, f(w) / 2)"),
        ("kiln.draw_ellipses(xy, [[10, 5]])", "kiln.ellipses(xy, [[5, 2.5]])"),
        ("kiln.draw_ellipses(xy, size=sizes)", "kiln.ellipses(xy, radii=sizes / 2)"),
        ("kiln.draw_ellipses(xy, None)", "kiln.ellipses(xy, None)"),
        ("kiln.draw_rect_rounded(1, 2, 3, 4, r)", "kiln.rect(1, 2, 3, 4, radius=r)"),
        (
            "kiln.draw_rect_rounded_corners(1, 2, 3, 4, a, b, c, d)",
            "kiln.rect(1, 2, 3, 4, radius=(a, b, c, d))",
        ),
        ("kiln.random_uniform()", "kiln.random()"),
        ("kiln.random_uniform(2)", "kiln.random(2, 1.0)"),
        ("kiln.random_uniform(high=2, low=1)", "kiln.random(1, 2)"),
    ],
)
def test_kiln_functions_take_their_new_call_shapes(codemod, old, new):
    out = run(codemod, f"import kiln\n\nv = {old}\n")
    assert out.code == f"import kiln\n\nv = {new}\n"
    assert out.errors == []


def test_angle_functions_become_math_and_bare_imports_follow(codemod):
    out = run(
        codemod,
        """
        import kiln
        from kiln import deg_to_rad, draw_ellipse, draw_rect_rounded, rect

        a = deg_to_rad(90) + kiln.rad_to_deg(1)
        draw_ellipse(0, 0, 10, 20)
        draw_rect_rounded(0, 0, 10, 20, 3)
        other.draw_ellipse(0, 0, 10, 20)
        """,
    )
    assert "from kiln import ellipse, rect\n" in out.code
    assert "import math\n" in out.code
    assert "a = math.radians(90) + math.degrees(1)" in out.code
    assert "ellipse(0, 0, 5, 10)\nrect(0, 0, 10, 20, radius=3)\n" in out.code
    assert "other.draw_ellipse(0, 0, 10, 20)" in out.code  # not Kiln's


def test_draw_variants_become_keywords(codemod):
    out = run(
        codemod,
        """
        img.draw_subsection(0, 0, 64, 64, 0, 0, 16, 16)
        tex.draw_subsection(1, 2, 3, 4, 5, 6)
        mesh.draw_wireframe()
        v.draw_instanced(kiln.PrimitiveMode.TRIANGLES, 0, 6, 100)
        v.draw_elements_instanced(None, 6, n)
        tex.draw_subsection(1, 2, 3, 4, 5)
        """,
    )
    assert "img.draw(0, 0, 64, 64, source=(0, 0, 16, 16))" in out.code
    assert "tex.draw(1, 2, 3, 4, source=(5, 6))" in out.code
    assert "mesh.draw(wireframe=True)" in out.code
    assert "v.draw(kiln.PrimitiveMode.TRIANGLES, 0, 6, instances=100)" in out.code
    assert "v.draw_elements(None, 6, instances=n)" in out.code
    assert any(e.startswith("7: tex.draw_subsection(...) with odd arguments") for e in out.errors)


def test_getters_and_setters_become_properties(codemod):
    out = run(
        codemod,
        """
        px = image.get_pixels()
        image.set_from_pixels(px)
        mesh.set_vertices(mesh.get_vertices() * 2)
        t.set_texture_min_mag_filter("nearest")
        t.set_texture_min_mag_filter("linear", "nearest")
        t.set_texture_wrap("repeat")
        t.enable_mipmaps()
        t.disable_mipmaps()
        img.set_anchor_percent(0.5, 0.5)
        img.set_anchor_point(3, 4)
        img.reset_anchor()
        y = foo(mesh.set_colors(c))
        """,
    )
    for line in (
        "px = image.pixels",
        "image.pixels = px",
        "mesh.vertices = mesh.vertices * 2",
        't.filter = "nearest"',
        't.filter = ("linear", "nearest")',
        't.wrap = "repeat"',
        "t.mipmaps = True",
        "t.mipmaps = False",
        "img.anchor = (0.5, 0.5)",
        "img.anchor_point = (3, 4)",
        "img.anchor = None",
    ):
        assert f"{line}\n" in out.code, line
    assert out.errors == [
        "13: mesh.set_colors(...) is not a statement (it is a property now): rewrite it by hand"
    ]


def test_keyed_state_becomes_subscription(codemod):
    out = run(
        codemod,
        """
        s.set_uniform("time", t)
        s.set_uniform("offset", dx, dy)
        s.set_uniform_texture("photo", img)
        s.set_uniform_texture("other", img, 2)
        s.load_material_file("a.glsl")
        mesh.set_attribute("age", ages)
        vbo.set_attribute("age", ages)
        x = mesh.get_attribute("age")
        ok = mesh.has_attribute("age") and not app.vbo.has_attribute("x")
        names = mesh.get_attribute_names() + app.vbo.get_attribute_names()
        row = app.grid.pattern("kick")
        app.grid.set_pattern("kick", "x...")
        seq.pattern(kick, "x...")
        """,
    )
    for line in (
        's["time"] = t',
        's["offset"] = (dx, dy)',
        's["photo"] = img',
        's["other"] = img',
        's.load_material("a.glsl")',
        'mesh.attributes["age"] = ages',
        'vbo.upload_attribute("age", ages)',  # a Vbo's set_attribute (2b-1)
        'x = mesh.attributes["age"]',
        'ok = "age" in mesh.attributes and "x" not in app.vbo.attribute_names',
        "names = list(mesh.attributes) + app.vbo.attribute_names",
        'row = app.grid.patterns["kick"]',
        'app.grid.patterns["kick"] = "x..."',
        'seq.pattern(kick, "x...")',  # a Sequencer's, two arguments
    ):
        assert f"{line}\n" in out.code, line
    assert any("unit is dropped" in n for n in out.notes)
    assert out.errors == []


def test_call_shape_prose_and_the_check(codemod, tmp_path, capsys):
    out = run(codemod, '"""Draw with draw_ellipse; read get_pixels() back."""\n')
    assert out.code == '"""Draw with ellipse; read pixels back."""\n'
    f = tmp_path / "a.py"
    f.write_text(
        "import kiln\n\nkiln.draw_ellipse(1, 2, 3, 4)\nmesh.get_vertices()\n"
        'app.grid.pattern("kick")\nseq.pattern(kick, "x")\n'
    )
    assert codemod.check([f]) == 1
    printed = capsys.readouterr().out
    assert "a.py:3: draw_ellipse" in printed
    assert "a.py:4: get_vertices" in printed
    assert "a.py:5: GridParameter.pattern" in printed
    assert "a.py:6" not in printed


def test_call_shapes_are_idempotent(codemod):
    src = "import kiln\n\nkiln.draw_ellipse(1, 2, 3, 4)\nmesh.draw_wireframe()\n"
    once = run(codemod, src).code
    assert run(codemod, once).code == once
