"""The oF name table and the quartodoc sections cover the whole public API."""

import importlib.util
import re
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
        "drain_calls",
        "pinned_clock",
        "render_frames",
    }


def test_a_method_may_have_its_own_reference_entry_but_it_must_exist(tmp_path, capsys, monkeypatch):
    module = _load()
    config = tmp_path / "_quarto.yml"
    config.write_text(
        module.QUARTO.read_text().replace(
            "        - Vbo.draw_instanced\n", "        - Vbo.no_such\n"
        )
    )
    monkeypatch.setattr(module, "QUARTO", config)

    assert module.main() == 1
    out = capsys.readouterr().out
    assert "in a quartodoc section but not public: Vbo.no_such" in out
    assert "Vbo.draw_instanced" not in out


def test_checker_requires_every_agents_name_and_member_in_the_table(tmp_path, capsys, monkeypatch):
    module = _load()
    text = module.PAGE.read_text()
    rows = [line for line in text.splitlines() if line.startswith("| none | `kiln.agents.")]
    assert any("`kiln.agents.Population.sense`" in row for row in rows)
    assert any("`kiln.agents.Tree.draw`" in row for row in rows)
    assert any("`kiln.agents.Senses.count`" in row for row in rows)
    page = tmp_path / "page.qmd"
    page.write_text(
        "\n".join(
            line
            for line in text.splitlines()
            if not line.startswith(
                ("| none | `kiln.agents.Population.sense`", "| none | `kiln.agents.seek`")
            )
        )
        + "\n"
    )
    monkeypatch.setattr(module, "PAGE", page)

    assert module.main() == 1
    out = capsys.readouterr().out
    assert "public but not in the oF table: agents.Population.sense" in out
    assert "public but not in the oF table: agents.seek" in out
    assert "agents.Tree.draw" not in out


def test_checker_requires_every_agents_class_in_a_quartodoc_section(tmp_path, capsys, monkeypatch):
    module = _load()
    config = tmp_path / "_quarto.yml"
    original = module.QUARTO.read_text()
    # Whatever the nesting, drop the agents.Tree entry and its package line.
    without_tree = re.sub(r"\n[ ]+- name: agents\.Tree\n[ ]+package: kiln\n", "\n", original)
    assert without_tree != original, "the agents.Tree entry was not found in _quarto.yml"
    config.write_text(without_tree)
    monkeypatch.setattr(module, "QUARTO", config)

    assert module.main() == 1
    assert (
        "public but not in a quartodoc section of _quarto.yml: agents.Tree"
        in capsys.readouterr().out
    )


def test_checker_reports_an_agents_name_that_does_not_exist(tmp_path, capsys, monkeypatch):
    module = _load()
    page = tmp_path / "page.qmd"
    page.write_text(
        module.PAGE.read_text().replace("`kiln.agents.Tree.tick`", "`kiln.agents.Tree.tock`")
    )
    monkeypatch.setattr(module, "PAGE", page)

    assert module.main() == 1
    out = capsys.readouterr().out
    assert "in the table but not in kiln: kiln.agents.Tree.tock" in out
    assert "public but not in the oF table: agents.Tree.tick" in out
