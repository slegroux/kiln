"""The notes of a GitHub release are its version's part of the CHANGELOG."""

from pathlib import Path

import pytest
from conftest import load_module

import kiln

ROOT = Path(__file__).resolve().parent.parent
release_notes = load_module("release_notes", ROOT / "scripts" / "release_notes.py")

LOG = """# Changelog

## [Unreleased]

- Later

## [1.1.0] - 2026-01-02

- New, under the [licence](LICENSE) and [the site](https://example.org)

## [1.0.0]

- First
"""


def test_a_version_gets_its_own_part_with_whole_links():
    text = release_notes.notes(LOG, "1.1.0")
    assert "(https://github.com/slegroux/kiln/blob/v1.1.0/LICENSE)" in text
    assert "(https://example.org)" in text and "/v1.1.0/kiln_gl-1.1.0-" in text
    assert "Later" not in text and "First" not in text
    assert release_notes.notes(LOG, "1.0.0").endswith("- First\n")


def test_a_version_without_notes_is_refused():
    with pytest.raises(ValueError, match="no notes under"):
        release_notes.notes(LOG, "1.2.0")


def test_the_version_in_the_source_has_notes():
    text = release_notes.notes((ROOT / "CHANGELOG.md").read_text(), kiln.__version__)
    # The install line on the release page is the README's.
    assert text.split("`")[1] in (ROOT / "README.md").read_text()
