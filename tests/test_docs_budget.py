"""The docs' committed media stay small: every clone of the repository carries them.

No GPU needed (not marked ``gpu``), so CI checks it on every push.
"""

import re
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Raised from 6 for the sound pages (user, 2026-10-10).
# Raised from 10 for the gallery and remix videos (plan kiln-docs-gallery-videos, 2026-10-12).
# Raised from 15 for videos with sound in the gallery and sound tutorials (user, 2026-10-14).
# Total raised from 25 to 30, and the gallery's page limit from 4 to 7 (user decision 2026-10-14).
# The gallery's limit raised from 7 to 9 for the remixes merged into it (user, 2026-10-14).
MEDIA_MB = 20  # the videos, posters, images and sounds under docs/**/media
TOTAL_MB = 30  # those plus the executed pages' output in docs/_freeze
PAGE_MB = 4  # one page's media and freeze output
PAGE_MB_OVERRIDES = {"gallery": 9}  # pages with a bigger limit


_UNTRACKED = {"_site", ".quarto", "reference"}  # docs/ build output, git-ignored


def _tracked() -> tuple[list[Path], bool]:
    """The files under docs/, and whether git listed them.

    Outside a git checkout (an unpacked sdist or a ``git archive`` extract)
    this walks docs/ instead, skipping the git-ignored build output.
    """
    try:
        out = subprocess.run(
            ["git", "ls-files", "-z", "docs"], cwd=ROOT, capture_output=True, check=True
        ).stdout.decode()
    except (OSError, subprocess.CalledProcessError):
        files = (ROOT / "docs").rglob("*") if (ROOT / "docs").is_dir() else ()
        paths = [f.relative_to(ROOT) for f in files if f.is_file()]
        return [p for p in paths if len(p.parts) > 2 and p.parts[1] not in _UNTRACKED], False
    return [Path(p) for p in out.split("\0") if p], True


def _committed() -> tuple[list[Path], bool]:
    """The tracked docs media and freeze output, and whether git listed them."""
    paths, from_git = _tracked()
    return [p for p in paths if "media" in p.parts[:-1] or p.parts[1] == "_freeze"], from_git


def _page(path: Path) -> str:
    """The page a file belongs to: ``tutorials/meshes`` for ``docs/tutorials/media/meshes-2.mp4``
    and for ``docs/_freeze/tutorials/meshes/<execute-results or figure-html>/...``."""
    parts = path.parts[1:]
    if parts[0] == "_freeze":
        return "/".join(parts[1:-2])
    where = parts[: parts.index("media")]
    return "/".join((*where, path.name.rsplit("-", 1)[0]))


def _owners() -> dict[Path, str]:
    """The page that references each media file, read from the frozen pages' output.

    A page can name its files after a sub-slug (``gallery-sound-1.mp4``,
    ``melodic-techno-live-1.mp4``); the freeze output says which page they are shown on.
    """
    owners: dict[Path, str] = {}
    for frozen in (ROOT / "docs" / "_freeze").glob("**/execute-results/html.json"):
        page = frozen.parent.parent.relative_to(ROOT / "docs" / "_freeze").as_posix()
        folder = Path("docs", *page.split("/")[:-1], "media")
        for name in set(re.findall(r"media/([\w.-]+\.\w+)", frozen.read_text())):
            owners.setdefault(folder / name, page)
    return owners


def _mb(n: int) -> float:
    return n / (1 << 20)


def test_committed_docs_media_and_freeze_output_stay_within_budget():
    files, from_git = _committed()
    sizes = {p: (ROOT / p).stat().st_size for p in files if (ROOT / p).exists()}
    media = sum(n for p, n in sizes.items() if "media" in p.parts[:-1])
    if from_git:  # a checkout has both; an sdist ships neither media nor freeze output
        assert media > 0 and sum(n for p, n in sizes.items() if p.parts[1] == "_freeze") > 0
    assert _mb(media) < MEDIA_MB, f"docs media: {_mb(media):.1f} MB"
    assert _mb(sum(sizes.values())) < TOTAL_MB, (
        f"docs media and freeze: {_mb(sum(sizes.values())):.1f} MB"
    )
    owners = _owners()
    pages = defaultdict(int)
    for path, n in sizes.items():
        pages[owners.get(path) or _page(path)] += n
    heavy = {
        page: f"{_mb(n):.1f} MB"
        for page, n in pages.items()
        if _mb(n) >= PAGE_MB_OVERRIDES.get(page, PAGE_MB)
    }
    assert not heavy, (
        f"pages over their limit ({PAGE_MB} MB unless listed) of media and freeze output: {heavy}"
    )


def test_pages_are_named_from_their_media_and_freeze_paths():
    assert _page(Path("docs/tutorials/media/noise-and-randomness-3.mp4")) == (
        "tutorials/noise-and-randomness"
    )
    assert _page(Path("docs/media/gallery-1.jpg")) == "gallery"
    freeze = "docs/_freeze/tutorials/images/execute-results/html.json"
    assert _page(Path(freeze)) == "tutorials/images"
    assert _page(Path("docs/_freeze/gallery/figure-html/cell-3-output-1.png")) == "gallery"
