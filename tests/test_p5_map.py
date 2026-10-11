"""Every Kiln name the p5.js page cites exists in ``kiln``."""

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "check_p5_map.py"

TABLE = """\
Prose citing `kiln.set_rect_mode` and `kiln.RectMode.CENTER`, and `draw_circle` unchecked.

```python
kiln.not_checked_in_code()
```

| p5.js | Kiln | Notes |
|---|---|---|
| `circle` | `kiln.draw_circle` | A radius, not a diameter. |
| `setup` | `App.setup` | |
| `createGraphics` | `kiln.Fbo` | `with fbo:` in the notes is not checked. |
| `random(array)` | `random.choice` | Python. |
| `p5.Vector` | `np.ndarray` | numpy. |
| `int` | `int` | A builtin. |
| `mouseX` | `App.mouse_x` | |
"""


def _load():
    spec = importlib.util.spec_from_file_location("check_p5_map", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _check(text, tmp_path, monkeypatch):
    module = _load()
    page = tmp_path / "page.qmd"
    page.write_text(text)
    monkeypatch.setattr(module, "PAGE", page)
    return module.main()


def test_checker_passes_when_every_cited_name_exists(tmp_path, capsys, monkeypatch):
    assert _check(TABLE, tmp_path, monkeypatch) == 0
    out = capsys.readouterr().out
    assert "checked 6 Kiln names and 3 Python names" in out
    assert "0 unknown names" in out


def test_checker_reports_a_misspelled_name_in_the_table(tmp_path, capsys, monkeypatch):
    text = TABLE.replace("`kiln.draw_circle` |", "`kiln.draw_cirle` |")
    assert _check(text, tmp_path, monkeypatch) == 1
    out = capsys.readouterr().out
    assert "cited but not in kiln: kiln.draw_cirle" in out
    assert "1 unknown names" in out


def test_checker_reports_a_misspelled_method_and_a_name_without_its_prefix(
    tmp_path, capsys, monkeypatch
):
    text = TABLE.replace("`App.mouse_x`", "`App.mouse_xx`").replace("`int` |", "`draw_circle` |")
    assert _check(text, tmp_path, monkeypatch) == 1
    out = capsys.readouterr().out
    assert "cited but not in kiln: App.mouse_xx" in out
    assert "in the Kiln column but neither Kiln nor Python: draw_circle" in out


def test_checker_reports_a_misspelled_name_in_the_prose(tmp_path, capsys, monkeypatch):
    text = TABLE.replace("`kiln.RectMode.CENTER`", "`kiln.RectMode.CENTRE`")
    assert _check(text, tmp_path, monkeypatch) == 1
    assert "cited but not in kiln: kiln.RectMode.CENTRE" in capsys.readouterr().out


def test_the_p5js_page_cites_only_real_kiln_names(capsys):
    assert _load().main() == 0
    assert "0 unknown names" in capsys.readouterr().out
