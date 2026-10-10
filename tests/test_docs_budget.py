"""The docs' committed media stay small: every clone of the repository carries them.

No GPU needed (not marked ``gpu``), so CI checks it on every push.
"""

import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MEDIA_MB = 6  # the videos, posters and images under docs/**/media
TOTAL_MB = 25  # those plus the executed pages' output in docs/_freeze
PAGE_MB = 4  # one page's media and freeze output


def _committed() -> list[Path]:
    """The tracked files under docs/ that are media or freeze output."""
    out = subprocess.run(
        ["git", "ls-files", "-z", "docs"], cwd=ROOT, capture_output=True, check=True
    ).stdout.decode()
    paths = [Path(p) for p in out.split("\0") if p]
    return [p for p in paths if "media" in p.parts[:-1] or p.parts[1] == "_freeze"]


def _page(path: Path) -> str:
    """The page a file belongs to: ``tutorials/meshes`` for ``docs/tutorials/media/meshes-2.mp4``
    and for ``docs/_freeze/tutorials/meshes/<execute-results or figure-html>/...``."""
    parts = path.parts[1:]
    if parts[0] == "_freeze":
        return "/".join(parts[1:-2])
    where = parts[: parts.index("media")]
    return "/".join((*where, path.name.rsplit("-", 1)[0]))


def _mb(n: int) -> float:
    return n / (1 << 20)


def test_committed_docs_media_and_freeze_output_stay_within_budget():
    files = _committed()
    sizes = {p: (ROOT / p).stat().st_size for p in files if (ROOT / p).exists()}
    media = sum(n for p, n in sizes.items() if "media" in p.parts[:-1])
    assert media > 0 and sum(n for p, n in sizes.items() if p.parts[1] == "_freeze") > 0
    assert _mb(media) < MEDIA_MB, f"docs media: {_mb(media):.1f} MB"
    assert _mb(sum(sizes.values())) < TOTAL_MB, (
        f"docs media and freeze: {_mb(sum(sizes.values())):.1f} MB"
    )
    pages = defaultdict(int)
    for path, n in sizes.items():
        pages[_page(path)] += n
    heavy = {page: f"{_mb(n):.1f} MB" for page, n in pages.items() if _mb(n) >= PAGE_MB}
    assert not heavy, f"pages over {PAGE_MB} MB of media and freeze output: {heavy}"


def test_pages_are_named_from_their_media_and_freeze_paths():
    assert _page(Path("docs/tutorials/media/noise-and-randomness-3.mp4")) == (
        "tutorials/noise-and-randomness"
    )
    assert _page(Path("docs/media/gallery-1.jpg")) == "gallery"
    freeze = "docs/_freeze/tutorials/images/execute-results/html.json"
    assert _page(Path(freeze)) == "tutorials/images"
    assert _page(Path("docs/_freeze/gallery/figure-html/cell-3-output-1.png")) == "gallery"
