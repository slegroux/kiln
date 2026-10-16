"""The oF name table and the quartodoc sections cover the whole public API."""

import re
from pathlib import Path

from conftest import load_module

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "check_api_map.py"


def _load():
    return load_module("check_api_map", SCRIPT)


def test_api_map_and_reference_are_complete(capsys):
    assert _load().main() == 0
    assert "0 missing" in capsys.readouterr().out


def test_checker_reports_a_missing_table_row_and_a_missing_reference_entry(
    tmp_path, capsys, monkeypatch
):
    module = _load()
    page = tmp_path / "page.qmd"
    page.write_text(module.PAGE.read_text().replace("`kiln.clear` |", "`kiln.no_such_name` |"))
    config = tmp_path / "_quarto.yml"
    config.write_text(module.QUARTO.read_text().replace("        - triangle\n", ""))
    monkeypatch.setattr(module, "PAGE", page)
    monkeypatch.setattr(module, "QUARTO", config)

    assert module.main() == 1
    out = capsys.readouterr().out
    assert "in the table but not in kiln: kiln.no_such_name" in out
    assert "public but not in the oF table: clear" in out
    assert "public but not in a quartodoc section of _quarto.yml: triangle" in out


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
    }


def test_a_method_may_have_its_own_reference_entry_but_it_must_exist(tmp_path, capsys, monkeypatch):
    module = _load()
    config = tmp_path / "_quarto.yml"
    config.write_text(
        module.QUARTO.read_text().replace(
            "        - Vbo.instance_count\n", "        - Vbo.no_such\n"
        )
    )
    monkeypatch.setattr(module, "QUARTO", config)

    assert module.main() == 1
    out = capsys.readouterr().out
    assert "in a quartodoc section but not public: Vbo.no_such" in out
    assert "Vbo.instance_count" not in out


def test_checker_requires_every_agents_name_and_member_in_the_table(tmp_path, capsys, monkeypatch):
    module = _load()
    text = module.PAGE.read_text()
    rows = [line for line in text.splitlines() if line.startswith("| none | `kiln.agents.")]
    assert any("`kiln.agents.Population.sense`" in row for row in rows)
    assert any("`kiln.agents.TreeView.draw`" in row for row in rows)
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
    assert "agents.TreeView.draw" not in out


def test_checker_requires_every_agents_class_in_a_quartodoc_section(tmp_path, capsys, monkeypatch):
    module = _load()
    config = tmp_path / "_quarto.yml"
    original = module.QUARTO.read_text()
    # Whatever the nesting, drop the agents.TreeView entry and its package line.
    without_tree = re.sub(r"\n[ ]+- name: agents\.TreeView\n[ ]+package: kiln\n", "\n", original)
    assert without_tree != original, "the agents.TreeView entry was not found in _quarto.yml"
    config.write_text(without_tree)
    monkeypatch.setattr(module, "QUARTO", config)

    assert module.main() == 1
    assert (
        "public but not in a quartodoc section of _quarto.yml: agents.TreeView"
        in capsys.readouterr().out
    )


def test_checker_reports_an_agents_name_that_does_not_exist(tmp_path, capsys, monkeypatch):
    module = _load()
    page = tmp_path / "page.qmd"
    page.write_text(
        module.PAGE.read_text().replace(
            "`kiln.agents.TreeView.draw`", "`kiln.agents.TreeView.drew`"
        )
    )
    monkeypatch.setattr(module, "PAGE", page)

    assert module.main() == 1
    out = capsys.readouterr().out
    assert "in the table but not in kiln: kiln.agents.TreeView.drew" in out
    assert "public but not in the oF table: agents.TreeView.draw" in out
