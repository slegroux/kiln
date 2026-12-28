"""Every Kiln name in the oF name table exists and is public."""

from pathlib import Path

import pytest
from conftest import load_module

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "check_api_map.py"


def _load():
    return load_module("check_api_map", SCRIPT)


def test_every_table_name_exists(capsys):
    assert _load().main() == 0
    assert "0 missing" in capsys.readouterr().out


def test_checker_reports_a_table_name_that_does_not_exist(tmp_path, capsys, monkeypatch):
    module = _load()
    text = module.PAGE.read_text()
    assert "`kiln.clear`," in text
    page = tmp_path / "page.qmd"
    page.write_text(text.replace("`kiln.clear`,", "`kiln.no_such_name`,"))
    monkeypatch.setattr(module, "PAGE", page)

    assert module.main() == 1
    out = capsys.readouterr().out
    assert "in the table but not in kiln: kiln.no_such_name" in out
    assert "kiln.clear_alpha" not in out


def test_checker_rejects_a_private_name_even_when_it_exists(tmp_path, capsys, monkeypatch):
    module = _load()
    import kiln.events

    assert hasattr(kiln.events, "_BUTTONS")
    with pytest.raises(AttributeError, match="private"):
        module.resolve("kiln.events._BUTTONS")
    page = tmp_path / "page.qmd"
    page.write_text(module.PAGE.read_text().replace("`kiln.clear`,", "`kiln.events._BUTTONS`,"))
    monkeypatch.setattr(module, "PAGE", page)

    assert module.main() == 1
    assert "in the table but not in kiln: kiln.events._BUTTONS" in capsys.readouterr().out


def test_a_window_property_resolves_without_a_running_app():
    """``kiln.window.width`` raises RuntimeError with no window; the checker reads it statically."""
    module = _load()
    assert module.resolve("kiln.window.width") is not None
    with pytest.raises(AttributeError):
        module.resolve("kiln.window.widht")


def test_kiln_testing_star_import_exports_only_its_helpers():
    namespace = {}
    exec("from kiln.testing import *", namespace)
    names = {n for n in namespace if not n.startswith("__")}
    assert names == {
        "Drop",
        "KeyPress",
        "KeyRelease",
        "MouseEnter",
        "MouseExit",
        "MouseMove",
        "MousePress",
        "MouseRelease",
        "MouseScroll",
        "drain_calls",
        "pinned_clock",
        "render_frames",
        "run_frames",
    }
