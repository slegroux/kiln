"""The oF name table and the quartodoc sections cover the whole public API."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "check_api_map.py"


def _load():
    spec = importlib.util.spec_from_file_location("check_api_map", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_api_map_and_reference_are_complete(capsys):
    assert _load().main() == 0
    assert "0 missing" in capsys.readouterr().out


def test_checker_reports_a_missing_table_row_and_a_missing_reference_entry(
    tmp_path, capsys, monkeypatch
):
    module = _load()
    page = tmp_path / "page.qmd"
    page.write_text(
        module.PAGE.read_text().replace("`kiln.draw_circle` |", "`kiln.no_such_name` |")
    )
    config = tmp_path / "_quarto.yml"
    config.write_text(module.QUARTO.read_text().replace("        - draw_triangle\n", ""))
    monkeypatch.setattr(module, "PAGE", page)
    monkeypatch.setattr(module, "QUARTO", config)

    assert module.main() == 1
    out = capsys.readouterr().out
    assert "in the table but not in kiln: kiln.no_such_name" in out
    assert "public but not in the oF table: draw_circle" in out
    assert "public but not in a quartodoc section of _quarto.yml: draw_triangle" in out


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
        "Scroll",
        "render_frames",
    }
