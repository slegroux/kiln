"""The CHANGELOG's old -> new table is generated from docs/naming.yml and kept in step."""

from pathlib import Path

from conftest import load_module

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "changelog_table.py"


def _load():
    return load_module("changelog_table", SCRIPT)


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
