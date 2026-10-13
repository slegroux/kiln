"""The CHANGELOG's old -> new table is generated from docs/naming.yml and kept in step."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "changelog_table.py"


def _load():
    spec = importlib.util.spec_from_file_location("changelog_table", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_changelog_table_matches_the_naming_spec(capsys):
    assert _load().main(["--check"]) == 0, capsys.readouterr().out


def test_table_lists_renamed_and_removed_rows_only():
    spec = '# --- shapes\n"circle": "circle"\n"old_name": "new_name"\n"gone_name": null\n'
    assert _load().table(spec).splitlines() == [
        "##### shapes",
        "",
        "| 0.1 | 0.2 |",
        "|---|---|",
        "| `old_name` | `new_name` |",
        "| `gone_name` | removed |",
    ]
