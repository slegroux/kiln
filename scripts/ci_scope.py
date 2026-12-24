#!/usr/bin/env python3
"""Which gate steps a commit's changed paths can affect (read by scripts/ci_local.sh).

    python3 scripts/ci_scope.py --base <sha> --head <sha> [--repo <checkout>]
    python3 scripts/ci_scope.py --paths-from - [--repo <checkout>]   # paths on stdin, one per line
    python3 scripts/ci_scope.py ... --files <step>                   # only that step's test files
    python3 scripts/ci_scope.py ... --tier direct                    # see "The direct tier"
    python3 scripts/ci_scope.py ... --base-tree <dir>               # see "Exports only"

``--repo`` is a checkout of the head commit (default: the repo this script is in): the
dependency facts are read from its files. Stdlib only (Python 3.9 and later), no kiln import,
about 1.5 s when it has to read the tree, none when the paths select everything on sight.

Output, one fact per line, words separated by single spaces (in zsh: ``${(f)"$(...)"}``)::

    all yes <reason>                    # everything is selected: every step below runs unscoped
    all no <N> changed paths            # or: the changed paths select the steps below
    group <name>                        # a source group the change reaches (a kiln.<sub> unit,
                                        #   examples, docs, ...), sorted; none if nothing is
    group exports-only <path>           # a core file that only gained exports (see below)
    group text-only <path>              # a source file whose code did not change (see below)
    run   <step> all <reason>           # the step runs with no file restriction
    run   <step> files <reason>         # it runs on just the ``file`` lines below
    run   <step> mark <reason>          # (gpu-heavy only) the mark stays in the gate's expression
    run   docs reference <reason>       # (direct tier only) the API reference alone
    skip  <step> <reason>
    file  <step> <path>                 # a test file of a ``files`` step (a plain repo path)

``--files <step>`` prints that step's paths alone, one per line, nothing for a step that is
``all`` or ``skip`` (the gate reads ``run <step> all|files`` first).

Scoped steps (the others, lint, types, the windowless test steps, build, always run: see the
module's "What is not scoped" below):

    full-gpu-slow  files with gpu or slow tests (the gate's mark expression still filters them);
                   and, for each changed ``docs`` page that has a one-frame still, that page's own
                   still-frame test (a node id), so a docs-only change checks the pages it touched
    gpu-heavy      run when a selected file has gpu_heavy tests, or a changed page has a still-frame
                   test: ``run gpu-heavy mark`` (no ``file`` lines: the gate keeps ``gpu_heavy`` in
                   its mark expression)
    full-audio     files with audio tests
    agents-slow    tests/test_agents_class*.py files with slow tests
    docs           the docs block (install, reference, render, site, freeze, media, gallery)
    perf           (direct tier only) the windowless timing tests

The direct tier (``--tier direct``, the gate's default; ``--full`` is the affected tier above).
Its selection is a subset of the affected one for every input, and it leaves the rest of the gate
as it is: the "everything" answers (the gate files, ``conftest.py``, ``pyproject.toml``,
``uv.lock``, an empty diff, a path no rule names, a file this Python cannot read, a deleted
module) are everything here too. What differs:

* A test file *directly* tests a changed module when it uses it itself: it imports it by name,
  uses a name that ``kiln/__init__`` or a subpackage ``__init__`` re-exports from it, names it in a
  ``"kiln.x.y"`` string, asks for a conftest fixture that does, imports a test helper that does,
  or (for a data file under ``src/kiln/<pkg>/``) names the file, or uses the module that loads it.
  It does not when it only reaches the module through another unit's imports (no window edge:
  a window test does not directly test the renderer for opening a window). Inside the module's
  own unit, a module that imports it counts as the module (``kiln.graphics.circle`` draws
  through the renderer: a test that calls it exercises it). The root ``kiln`` is a use only for a
  name it defines or serves itself, not for the names it re-exports.
* A core module's change selects everything, as in the affected tier (the gate then runs the
  whole affected tier for it: see ``scripts/ci_local.sh``). Nothing narrows it: a core module is
  what every test goes through, except for a change that only adds exports (below).
* ``OTHER_SUBJECT`` (the example, notebook and docs tests, and the files that test one example)
  is selected only by a change to its own subject, never by a kiln module: a docs helper
  selects the tests that name it, a docs page its still-frame test, an example the tests that
  name it and its one-run test in
  tests/test_examples.py (``SMOKE_TEST``: ``test_example_runs_120_frames_and_exits[09_gui.py]``,
  ...; an example with none gets the first test there that names it). Every example the change
  reaches (the affected tier's reach) has its smoke test run.
  A helper under examples/ (``_common.py``) is a use of every example that imports it, so its
  change reaches them all. A changed example that nothing checks (no one-run test of its own or
  of an example that imports it, no first test, no test naming it) would select nothing: every
  example's one-run test runs instead, and the step's reason says so (``Scope.lonely``).
* A changed test file always selects itself; a change under ``src/kiln`` and no docs file builds
  the API reference only (``run docs reference``), an example change builds no docs.
* ``--files`` and the ``file`` lines name node ids where a step runs only some tests of a file.

Exports only (``--base-tree <dir>``, both tiers): ``<dir>`` holds the base commit's copies of the
changed ``src/kiln`` files. A core file whose change against its copy there only adds exports (a
new top-level import, a name added to a ``from`` import or to a plain-list ``__all__``) is an
ordinary change: it is reported as ``group exports-only <path>`` and selects like a non-core
module. Any other change to it, a file missing from either tree, or no ``--base-tree``, leaves it
core.

Text only (``--base-tree``, both tiers): a ``src/kiln`` file whose change against its copy there
is only in comments, docstrings and layout has the same code, so no test's result can change
through it: it selects the API reference (built from the docstrings) and no test, core or not. It
is reported as ``group text-only <path>``.

What is not scoped: the windowless test steps (about 100 s, run side by side) are also what
catches a module that no longer imports, since ``import kiln`` loads the graphics, gui, video and
window code eagerly and ``collect`` imports every test file on 3.11; the scoped steps rely on
what a test *uses*, which is below. So the windowless steps stay whole.

How a change selects tests. Dependency facts come from the files, not from a list:

* Nodes are the ``kiln`` modules (``src/kiln``), the tests, the examples, the docs pages and
  helpers, ``bench`` and ``scripts``. An edge is *use*: an import (at any depth), an attribute
  such as ``kiln.circle`` or ``kiln.sound.effects.Reverb`` resolved through the packages'
  re-exports to the module that defines it, a ``"kiln.x.y"`` string, a conftest fixture a test
  asks for, and a file a test names (``DOCS``, ``EXAMPLES``, ``load_example``, ``bench/x.py``).
* A package whose ``__init__`` only imports (a facade: ``sound``, ``agents``, ``gui``) passes
  nothing on: a change deep in ``sound`` reaches the tests that use that module, not every test
  that uses some other name in ``kiln.agents``. Editing the facade itself reaches all its users.
* A test that carries the ``gpu`` mark opens a window, so it uses what the window code imports
  (the renderer, the gui layer, events, the midi message type).
* Core modules select everything (but see "Exports only"): the declared ones (``kiln/__init__``,
  ``app``, ``_state``, ``_window``) and every module used by five or more other units (today
  ``color`` and ``utils``). So do ``tests/conftest.py``, ``tests/_*.py``, ``pyproject.toml``,
  ``uv.lock``, the gate scripts, an empty diff, a path under ``src/kiln`` the checkout does not have
  (deleted, renamed away), a deleted ``docs/*.py`` helper, any path in a nested ``tests/`` folder,
  any path no rule below names, and any file under src, tests, examples, docs, bench or scripts that
  this Python cannot parse (it may be valid for the project's newer one: left out of the graph it
  would select nothing, so the reason names it and everything runs).
* Hand rules, for what imports cannot show: ``docs/**`` runs the ``docs`` step, and reaches
  tests only through its python helpers (Quarto re-executes a changed page in the docs step);
  ``examples/**`` reaches the tests that load examples; ``src/kiln/**`` runs ``docs`` (the API
  reference is built from it); a data file under ``src/kiln/<pkg>/`` (shaders, fonts) reaches the
  modules of that package; ``scripts/docs_*`` and ``scripts/render_*`` run ``docs``; the top-level
  prose files and ``.github`` select no step. A data file under ``docs/`` (a picture, a style, a
  yaml file) or a page that is gone reaches the tests that name it, or the folder it is in.
  A changed test file selects itself; ``tests/test_docs_gallery.py`` also runs ``docs``, whose
  step runs it.
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
import re
import subprocess
import sys
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

PKG = "kiln"
DECLARED_CORE = frozenset({"kiln", "kiln._state", "kiln._window", "kiln.app"})
DECLARED_CORE_PATHS = frozenset(
    {"src/kiln/__init__.py", "src/kiln/_state.py", "src/kiln/_window.py", "src/kiln/app.py"}
)
CORE_MIN_UNITS = 5  # a module used by this many other units is core
UNIT_ALIAS = {"_midi_fake": "midi", "_notebook_ipc": "notebook"}
WINDOW_MODULES = ("kiln._window", "kiln.app", "kiln._state")  # what a gpu test opens

STEPS = ("full-gpu-slow", "gpu-heavy", "full-audio", "agents-slow", "docs")
DIRECT_STEPS = (*STEPS, "perf")  # the direct tier also scopes the windowless timing tests
TIERS = ("affected", "direct")

EVERYTHING = (
    r"tests/conftest\.py",
    r"tests/_[^/]*\.py",
    r"pyproject\.toml",
    r"uv\.lock",
    r"scripts/ci_local\.sh",
    r"scripts/ci_scope\.py",
)
INERT = r"(README|CONTRIBUTING|CHANGELOG|LICENSE|NOTICE|CLAUDE)[^/]*|\.gitignore|\.github/.*"
DOCS_SCRIPT = r"scripts/(docs_|render_)[^/]*"
# The test files the docs step's own pytest run (docs-gallery, in scripts/ci_local.sh) takes: they
# read the rendered site, so the windowless steps leave them to that run when it happens, and
# a change to one must run the docs step. tests/test_ci_scope.py compares this with the script.
DOCS_CHAIN_TESTS = frozenset({"tests/test_docs_gallery.py"})
GENERATED_DOCS = r"docs/(_freeze|_site|\.quarto)/.*"  # build output no test reads

# tests/test_docs_still_frames.py is parametrized by page (ids like ``tutorials/ecosystems.qmd``):
# the pages it takes are the ones this pattern finds (the test file's own PAGES rule, which
# tests/test_ci_scope.py compares with this one), so a node id never names a page it lacks.
STILL_TEST = "tests/test_docs_still_frames.py"
STILL_FUNCTION = "test_one_frame_stills_draw_their_second_frame_the_same"
# The direct tier leaves these test files to a change that is their own subject (a docs page or
# helper, an example, the notebook code): a change to a kiln module selects them only in the
# affected tier, whatever they use of it. The files whose whole subject is one example (they load
# it at module level and check how it behaves) are among them: test_remixes, test_demo_track,
# test_meadow, test_ripple_pool.
OTHER_SUBJECT = (
    r"tests/test_examples\.py",
    r"tests/test_notebook\.py",
    r"tests/test_docs_[^/]*\.py",
    r"tests/test_(remixes|demo_track|meadow|ripple_pool)\.py",
)
# The runs-and-exits check of an example: a test in this file whose name says so (the pages' own
# naming: ``test_example_runs_120_frames_and_exits[09_gui.py]``, ``test_example_draws_120_frames``,
# ``test_protagonist_runs_120_frames_without_a_mind``). tests/test_ci_scope.py checks every example
# the file smoke-tests is found here, and the ids against what pytest collects.
EXAMPLES_TEST = "tests/test_examples.py"
SMOKE_TEST = re.compile(r"test_\w*120_frames\w*")
STILL_PAGE = re.compile(r"(?<![\w.])still\((?![^\n]*\b(frames|events)=)")
STILL_PAGE_PATHS = (r"docs/[^/]+\.qmd", r"docs/tutorials/[^/]+\.qmd")


# --- reading the tree -------------------------------------------------------------------------


def _parse(path: Path, repo: Path, bad: list[str]) -> ast.Module | None:
    """The syntax tree of a file; one this parser cannot read is named in ``bad``. The table runs
    under the system Python (3.9 on a Mac), the project on 3.11 and later: a test using ``match``
    parses for the project and not here, and a file left out of the graph would select nothing."""
    try:
        return ast.parse(path.read_text(encoding="utf-8"))
    except (SyntaxError, ValueError, UnicodeError, OSError, RecursionError):
        bad.append(str(path.relative_to(repo)))
        return None


def _module_name(rel: Path) -> str:
    parts = list(rel.with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _unit(module: str) -> str:
    parts = module.split(".")
    unit = parts[1] if len(parts) > 1 else PKG
    return UNIT_ALIAS.get(unit, unit)


def raises_only(body: list[ast.stmt]) -> bool:
    """A function body that only raises (after a docstring, perhaps under an ``if``). A module
    ``__getattr__`` that imports a submodule lazily is behaviour: what it loads is its own."""
    return all(
        isinstance(s, ast.Raise)
        or (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))
        or (isinstance(s, ast.If) and raises_only(s.body) and raises_only(s.orelse))
        for s in body
    )


def _is_facade(tree: ast.Module) -> bool:
    """True for an ``__init__`` that only imports (and says ``__all__``): it adds no behaviour."""

    def plain(stmt: ast.stmt) -> bool:
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
            return True  # the docstring
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            return True
        if isinstance(stmt, ast.FunctionDef):  # a module `__getattr__` that only raises, `__dir__`
            return stmt.name == "__dir__" or (stmt.name == "__getattr__" and raises_only(stmt.body))
        if isinstance(stmt, ast.If):  # `if TYPE_CHECKING:` with imports only
            return all(plain(s) for s in stmt.body) and all(plain(s) for s in stmt.orelse)
        if isinstance(stmt, (ast.Assign, ast.AnnAssign)):
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target]
            return all(isinstance(t, ast.Name) and t.id == "__all__" for t in targets)
        return False

    return all(plain(s) for s in tree.body)


def _from_base(node: ast.ImportFrom, module: str | None, is_pkg: bool) -> str:
    """The absolute module a ``from ... import`` names (relative levels resolved)."""
    if not node.level:
        return node.module or ""
    parts = (module or "").split(".")
    pkg = parts if is_pkg else parts[:-1]
    base = pkg[: len(pkg) - (node.level - 1)]
    return ".".join(base + ([node.module] if node.module else []))


@dataclass
class Tree:
    """The kiln modules and what each package re-exports, enough to resolve a name."""

    modules: dict[str, str]  # module -> repo-relative path
    reexports: dict[str, dict[str, tuple[str, str]]]  # package -> bound name -> (module, name)
    facades: set[str]

    def resolve(self, module: str, name: str, depth: int = 0, own: bool = False) -> set[str]:
        """The nodes using ``module.name`` depends on (the defining module, and the packages
        it passed through). ``own`` (the direct tier): the root ``kiln`` is a use only for a name
        it defines or serves itself, not one it re-exports, which would make every ``kiln.circle``
        a use of ``kiln/__init__.py``."""
        if f"{module}.{name}" in self.modules:
            return {f"{module}.{name}"}
        found = self.reexports.get(module, {}).get(name)
        if found is None or depth > 8:
            return {module}
        target, original = found
        out = set() if own and module == PKG else {module}
        if target == module:
            return out
        if target in self.reexports or any(m.startswith(target + ".") for m in self.modules):
            out |= self.resolve(target, original, depth + 1, own)
        else:
            out.add(target)
        return out


@dataclass
class Facts:
    """What one walk over a syntax tree finds (one walk: the parse is most of the run time)."""

    imports: list[ast.Import | ast.ImportFrom] = field(default_factory=list)
    attrs: list[ast.Attribute] = field(default_factory=list)
    strings: set[str] = field(default_factory=set)
    args: set[str] = field(default_factory=set)
    marks: set[str] = field(default_factory=set)  # N in `pytest.mark.N`


_SKIP = (ast.Name, ast.Constant)


def scan(tree: ast.AST) -> Facts:
    facts = Facts()
    stack: list[ast.AST] = [tree]
    while stack:
        node = stack.pop()
        kind = type(node)
        if kind is ast.Constant:
            if isinstance(node.value, str):  # type: ignore[attr-defined]
                facts.strings.add(node.value)  # type: ignore[attr-defined]
            continue
        if kind is ast.Name:
            continue
        if kind is ast.Attribute:
            facts.attrs.append(node)  # type: ignore[arg-type]
            inner = node.value  # type: ignore[attr-defined]
            if isinstance(inner, ast.Attribute) and inner.attr == "mark":
                facts.marks.add(node.attr)  # type: ignore[attr-defined]
        elif kind is ast.Import or kind is ast.ImportFrom:
            facts.imports.append(node)  # type: ignore[arg-type]
        elif kind is ast.arg:
            facts.args.add(node.arg)  # type: ignore[attr-defined]
        for name in node._fields:
            value = getattr(node, name, None)
            if isinstance(value, list):
                stack.extend(v for v in value if isinstance(v, ast.AST))
            elif isinstance(value, ast.AST):
                stack.append(value)
    return facts


def read_tree(repo: Path, bad: list[str]) -> tuple[Tree, dict[str, Facts]]:
    modules: dict[str, str] = {}
    facts: dict[str, Facts] = {}
    reexports: dict[str, dict[str, tuple[str, str]]] = {}
    facades: set[str] = set()
    src = repo / "src"
    for path in sorted((src / PKG).rglob("*.py")):
        name = _module_name(path.relative_to(src))
        tree = _parse(path, repo, bad)
        if tree is None:
            continue
        modules[name] = str(path.relative_to(repo))
        facts[name] = found = scan(tree)
        if path.name == "__init__.py":
            table: dict[str, tuple[str, str]] = {}
            for node in found.imports:
                if isinstance(node, ast.ImportFrom):
                    base = _from_base(node, name, True)
                    for alias in node.names:
                        table[alias.asname or alias.name] = (base, alias.name)
            reexports[name] = table
            if _is_facade(tree):
                facades.add(name)
    return Tree(modules, reexports, facades), facts


# --- what a piece of code uses -------------------------------------------------------------------


def uses(
    facts: Facts,
    tr: Tree,
    module: str | None = None,
    is_pkg: bool = False,
    strings: bool = True,
    own: bool = False,
) -> set[str]:
    """The kiln modules the code behind ``facts`` uses (import, attribute, and with ``strings`` a
    dotted ``"kiln.x.y"`` string: a test's importorskip or monkeypatch target; in the package a
    module's name in a string is a lookup, not a use). A string ``"kiln.x."`` ending in a dot is
    the front of a name built at run time: it uses every module under it. ``own``: see
    ``Tree.resolve``; a bare ``import kiln`` is then no use of the root module either."""
    out: set[str] = set()
    env: dict[str, str] = {}  # a name bound to a kiln module or package
    for node in facts.imports:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in tr.modules and not (own and alias.name == PKG):
                    out.add(alias.name)
                if alias.name == PKG or alias.name.startswith(PKG + "."):
                    env[alias.asname or alias.name.split(".")[0]] = (
                        alias.name if alias.asname else PKG
                    )
        else:
            base = _from_base(node, module, is_pkg)
            if base not in tr.modules:
                continue
            for alias in node.names:
                out.update(tr.resolve(base, alias.name, own=own))
                if f"{base}.{alias.name}" in tr.modules:
                    env[alias.asname or alias.name] = f"{base}.{alias.name}"
    for text in facts.strings:
        if not text.startswith(PKG + "."):
            continue
        # importlib.import_module(f"kiln.sound.fxc.{name}"): the front, "kiln.sound.fxc."
        if re.fullmatch(rf"{PKG}(\.\w+)+\.", text):
            out.update(m for m in tr.modules if m.startswith(text))
        elif strings and re.fullmatch(rf"{PKG}(\.\w+)+", text):
            _walk(PKG, text.split(".")[1:], tr, out, own)
    for node in facts.attrs:
        chain: list[str] = []
        cur: ast.expr = node
        while isinstance(cur, ast.Attribute):
            chain.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name) and cur.id in env:
            _walk(env[cur.id], chain[::-1], tr, out, own)
    return out


def _walk(module: str, attrs: list[str], tr: Tree, out: set[str], own: bool = False) -> None:
    for attr in attrs:
        if module not in tr.modules:
            return
        out.update(tr.resolve(module, attr, own=own))
        if f"{module}.{attr}" not in tr.modules:
            return
        module = f"{module}.{attr}"


_QMD_FROM = re.compile(r"^\s*from\s+(kiln[\w.]*)\s+import\s+(\([^)]*\)|[^\n]*)", re.M)
_QMD_ATTR = re.compile(r"\bkiln((?:\.[A-Za-z_]\w*)+)")


def uses_in_text(text: str, tr: Tree, own: bool = False) -> set[str]:
    """The same, for a page's prose and code (a regex scan: it may over-select, never under)."""
    out: set[str] = set()
    for base, names in _QMD_FROM.findall(text):
        for name in re.findall(r"[A-Za-z_]\w*", names):
            if base in tr.modules:
                out.update(tr.resolve(base, name, own=own))
    for chain in _QMD_ATTR.findall(text):
        _walk(PKG, chain.strip(".").split("."), tr, out, own)
    return out


# --- the graph -----------------------------------------------------------------------------------


def _fixtures(tree: ast.Module, tr: Tree, own: bool = False) -> dict[str, set[str]]:
    """Each non-autouse fixture in conftest.py -> the kiln modules its body uses."""
    out: dict[str, set[str]] = {}
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        marks = [ast.unparse(d) for d in node.decorator_list]
        if any("fixture" in m for m in marks) and not any("autouse" in m for m in marks):
            out[node.name] = uses(scan(node), tr, own=own)
    return out


@dataclass
class Graph:
    tree: Tree
    deps: dict[str, set[str]] = field(default_factory=dict)  # node -> nodes it uses
    core_uses: dict[str, set[str]] = field(default_factory=dict)  # node -> core modules used
    marks: dict[str, set[str]] = field(default_factory=dict)  # test file -> its mark names
    core: set[str] = field(default_factory=set)
    rdeps: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    tests: list[str] = field(default_factory=list)
    groups: dict[str, str] = field(default_factory=dict)  # node -> group name
    window: set[str] = field(default_factory=set)  # what a gpu test's window uses
    still_pages: set[str] = field(default_factory=set)  # pages under docs/ with a still-frame test
    unparsed: list[str] = field(default_factory=list)  # files this parser cannot read: see _parse
    texts: dict[str, str] = field(default_factory=dict)  # test file -> its source text
    docs_readers: set[str] = field(default_factory=set)  # tests that read files under docs/
    # The direct tier's facts (see "The direct tier" in the module docstring):
    direct: dict[str, set[str]] = field(default_factory=dict)  # test -> kiln modules it uses itself
    names: dict[str, set[str]] = field(default_factory=dict)  # test -> foreign files it names
    module_strings: dict[str, set[str]] = field(default_factory=dict)  # module -> its strings
    smoke: dict[str, list[str]] = field(default_factory=dict)  # example file -> its smoke ids
    first_test: dict[str, str] = field(default_factory=dict)  # example file -> first test naming it

    def units_using(self) -> dict[str, set[str]]:
        out: dict[str, set[str]] = defaultdict(set)
        for node, deps in self.deps.items():
            if node in self.tree.modules and node != PKG:
                for dep in deps | self.core_uses.get(node, set()):
                    if _unit(dep) != _unit(node):
                        out[dep].add(_unit(node))
        return out


def build(repo: Path) -> Graph:
    bad: list[str] = []
    tr, module_facts = read_tree(repo, bad)
    raw: dict[str, set[str]] = {}
    for name, found in module_facts.items():
        is_pkg = tr.modules[name].endswith("__init__.py")
        raw[name] = {d for d in uses(found, tr, name, is_pkg, strings=False) if d != name}
    g = Graph(tr, unparsed=bad)
    g.module_strings = {name: found.strings for name, found in module_facts.items()}
    g.core = set(DECLARED_CORE)
    importers: dict[str, set[str]] = defaultdict(set)
    for name, deps in raw.items():
        if name in g.core:
            continue
        for dep in deps:
            if dep != PKG and _unit(dep) != _unit(name):
                importers[dep].add(_unit(name))
    g.core |= {m for m, units in importers.items() if len(units) >= CORE_MIN_UNITS}

    def add(node: str, deps: set[str]) -> None:
        g.deps[node] = {d for d in deps if d not in g.core and d != node}
        g.core_uses[node] = {d for d in deps if d in g.core}

    for name, deps in raw.items():
        add(name, deps)
        g.groups[name] = _unit(name)
    window: set[str] = set()
    for name in WINDOW_MODULES:
        window |= g.deps.get(name, set()) | (raw.get(name, set()) - g.core)
    g.window = window

    # The other python and text files that use kiln: examples, docs, bench, scripts.
    foreign: dict[str, str] = {}  # repo path -> group
    # The helper modules the examples import by name (examples/_common.py): an example that imports
    # one uses it, so a change to the helper reaches every example that imports it.
    helper_paths = {
        p.stem: str(p.relative_to(repo))
        for p in sorted((repo / "examples").glob("_*.py"))
        if p.stem != "__init__"
    }
    for top, group in (
        ("examples", "examples"),
        ("docs", "docs"),
        ("bench", "bench"),
        ("scripts", "scripts"),
    ):
        for path in sorted((repo / top).rglob("*")) if (repo / top).is_dir() else []:
            if not path.is_file() or "__pycache__" in path.parts or "_freeze" in path.parts:
                continue
            rel = str(path.relative_to(repo))
            if path.suffix == ".py":
                tree = _parse(path, repo, bad)
                deps = uses(scan(tree), tr) if tree else set()
                if tree and group == "examples":  # `from _common import run_example`
                    deps |= {
                        helper_paths[m]
                        for m in _imported_roots(tree)
                        if m in helper_paths and helper_paths[m] != rel
                    }
                add(rel, deps)
                foreign[rel] = group
            elif path.suffix == ".qmd":
                try:
                    text = path.read_text(encoding="utf-8", errors="replace")
                except OSError:  # gone since the listing: the tree is not the one we were given
                    bad.append(rel)
                    continue
                add(rel, uses_in_text(text, tr))
                foreign[rel] = group
                if any(re.fullmatch(p, rel) for p in STILL_PAGE_PATHS) and STILL_PAGE.search(text):
                    g.still_pages.add(rel)
            elif top in ("bench", "scripts"):
                add(rel, set())
                foreign[rel] = group
    g.groups.update(foreign)

    # The tests.
    fixtures: dict[str, set[str]] = {}
    fixtures_own: dict[str, set[str]] = {}
    conftest = repo / "tests" / "conftest.py"
    if conftest.is_file() and (ctree := _parse(conftest, repo, bad)):
        fixtures = _fixtures(ctree, tr)
        fixtures_own = _fixtures(ctree, tr, own=True)
    texts: dict[str, str] = {}
    test_facts: dict[str, Facts] = {}
    helpers = {p.stem: str(p.relative_to(repo)) for p in (repo / "tests").glob("*.py")}
    for path in sorted((repo / "tests").glob("test_*.py")):
        rel = str(path.relative_to(repo))
        tree = _parse(path, repo, bad)
        if tree is None:
            continue
        g.tests.append(rel)
        test_facts[rel] = found = scan(tree)
        texts[rel] = path.read_text(encoding="utf-8", errors="replace")
        g.marks[rel] = found.marks
    by_name = {Path(p).name: p for p in foreign if not p.startswith(("docs/", "examples/"))}
    own_deps: dict[str, set[str]] = {}  # what each test file itself uses (the direct tier)
    for rel, found in test_facts.items():
        deps = uses(found, tr)
        mine = uses(found, tr, own=True)
        for text in found.strings:  # a snippet a test runs in a subprocess
            if "kiln" in text and "import " in text:
                try:
                    snippet = scan(ast.parse(text))
                    deps |= uses(snippet, tr)
                    mine |= uses(snippet, tr, own=True)
                except (SyntaxError, ValueError, RecursionError):  # newer syntax: read it as text
                    deps |= uses_in_text(text, tr)
                    mine |= uses_in_text(text, tr, own=True)
        names = found.args | found.strings
        for fixture, fdeps in fixtures.items():
            if fixture in names:
                deps |= fdeps
                mine |= fixtures_own[fixture]
        own_deps[rel] = mine
        for node in found.imports:  # `from _class_helpers import x`, `import test_agents`
            mods = [node.module] if isinstance(node, ast.ImportFrom) and not node.level else []
            mods += [a.name for a in node.names] if isinstance(node, ast.Import) else []
            deps |= {helpers[m.split(".")[0]] for m in mods if m and m.split(".")[0] in helpers}
        text = texts[rel]
        for pattern, top in (
            (r"\bDOCS\b|render_module|[\"']docs[\"']|\bdocs/", "docs/"),
            (r"\bEXAMPLES\b|load_example|\bexamples/", "examples/"),
            (r"\bBENCH\b", "bench/"),
        ):
            if re.search(pattern, text):
                deps |= {p for p in foreign if p.startswith(top)}
            if top == "docs/":
                g.docs_readers.add(rel)
        deps |= {p for name, p in by_name.items() if name in text}
        if "gpu" in g.marks[rel]:
            deps |= window
        add(rel, deps)
    helper_own: dict[str, set[str]] = {}
    for rel in helpers.values():
        if rel not in g.deps:
            tree = _parse(repo / rel, repo, bad)
            # conftest's autouse fixtures import sound lazily and act only when it is loaded:
            # they are not a use by every test that imports a helper from it
            if tree is not None and rel != "tests/conftest.py":
                add(rel, uses(scan(tree), tr))
                helper_own[rel] = uses(scan(tree), tr, own=True)
            else:
                add(rel, set())
                helper_own[rel] = set()
        else:
            helper_own[rel] = own_deps.get(rel, set())

    # The direct tier's facts: what a test file itself uses (no window edge; a helper module it
    # imports counts as its own code), and which examples, docs and scripts it names.
    for rel, found in test_facts.items():
        mine = set(own_deps[rel])
        for node in found.imports:
            mods = [node.module] if isinstance(node, ast.ImportFrom) and not node.level else []
            mods += [a.name for a in node.names] if isinstance(node, ast.Import) else []
            for mod in mods:
                helper = helpers.get(mod.split(".")[0]) if mod else None
                if helper and helper != rel:
                    mine |= helper_own.get(helper, set())
        g.direct[rel] = mine
        globs = [c for c in found.strings if _is_path_glob(c)]
        g.names[rel] = {p for p in foreign if _names(p, texts[rel], globs)}
    examples = {Path(p).name for p in foreign if p.startswith("examples/")}
    if (etest := repo / EXAMPLES_TEST).is_file() and (etree := _parse(etest, repo, bad)):
        g.smoke, g.first_test = _example_tests(etree, etest.read_text("utf-8", "replace"), examples)

    g.texts = texts
    # pytest collects nested test directories; the graph reads only the top of tests/
    bad.extend(
        str(p.relative_to(repo))
        for p in sorted((repo / "tests").rglob("*.py"))
        if p.parent != repo / "tests" and "__pycache__" not in p.parts
    )
    for node, deps in g.deps.items():
        if node in tr.facades:
            continue  # a facade passes nothing on; editing it reaches its users (they name it)
        for dep in deps:
            g.rdeps[dep].add(node)
    g.unparsed = sorted(set(bad))
    return g


def _mentions(name: str, text: str) -> bool:
    """Whether a file name is in the text as a name, not as the tail of a longer one
    (``showcase.py`` is not in ``3d_showcase.py``)."""
    return re.search(rf"(?<![\w.-]){re.escape(name)}", text) is not None


def _imported_roots(tree: ast.Module) -> set[str]:
    """The top-level module names a syntax tree imports (``import a.b``, ``from c import d``)."""
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and not node.level and node.module:
            out.add(node.module.split(".")[0])
    return out


def _is_path_glob(text: str) -> bool:
    """A string that is a file pattern (``remix_*.py``, ``tutorials/*.qmd``): only path characters,
    a ``*``, and some literal name besides the extension. A bare ``*``, ``*.py``, or a regex or a
    sentence with a ``*`` in it is not one: ``fnmatch`` would match it with every file."""
    return (
        "*" in text
        and ".*" not in text  # a regex
        and re.fullmatch(r"[\w./*-]+", text) is not None
        and len(re.sub(r"\*+|\.\w+$", "", text).replace("/", "")) >= 3
    )


def _names(path: str, text: str, globs: list[str]) -> bool:
    """Whether a test file's text names a file under docs, examples, bench or scripts: its file
    name, a docs helper's module name (``import _render``), or a glob a test lists it with."""
    base = path.rpartition("/")[2]
    if _mentions(base, text):
        return True
    if (path.startswith("docs/") or path.startswith("examples/_")) and base.endswith(".py"):
        if re.search(rf"(?<![\w.]){re.escape(base[:-3])}\b", text):
            return True
    return any(fnmatch.fnmatch(path, g) or fnmatch.fnmatch(path, "*/" + g) for g in globs)


_PLAIN_ID = re.compile(r"[\x20-\x7e]+")  # pytest keeps printable ASCII in an id as it is


def _param_ids(func: ast.FunctionDef) -> list[tuple[str, set[str]]] | None:
    """The pytest ids of a function with one ``parametrize`` of constants, each with the strings
    in its values; ``[("", ...)]`` for none; None when the ids cannot be known from the syntax
    alone (any keyword such as ``ids=`` or ``indirect=``, a value that is not a plain printable
    string or int, a row of the wrong width, two rows with one id): the caller then selects the
    whole function, which is always a valid node id."""
    marks = [
        d
        for d in func.decorator_list
        if isinstance(d, ast.Call) and ast.unparse(d.func).endswith("mark.parametrize")
    ]
    if not marks:
        return [
            (
                "",
                {
                    n.value
                    for n in ast.walk(func)
                    if isinstance(n, ast.Constant) and isinstance(n.value, str)
                },
            )
        ]
    call = marks[0]
    if (
        len(marks) > 1
        or call.keywords
        or len(call.args) != 2
        or not isinstance(call.args[1], (ast.List, ast.Tuple))
        or not _is_str(call.args[0])
    ):
        return None
    width = len([n for n in call.args[0].value.split(",") if n.strip()])  # type: ignore[attr-defined]
    out: list[tuple[str, set[str]]] = []
    for item in call.args[1].elts:
        if width == 1:
            values = [item]
        elif isinstance(item, (ast.Tuple, ast.List)) and len(item.elts) == width:
            values = item.elts
        else:
            return None
        if not all(
            isinstance(v, ast.Constant)
            and (
                (isinstance(v.value, str) and _PLAIN_ID.fullmatch(v.value))
                or (isinstance(v.value, int) and not isinstance(v.value, bool))
            )
            for v in values
        ):
            return None
        out.append(
            ("-".join(str(v.value) for v in values), {v.value for v in values if _is_str(v)})  # type: ignore[attr-defined]
        )
    if len({ident for ident, _ in out}) != len(out):
        return None
    return out


def _is_str(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def _example_tests(
    tree: ast.Module, text: str, examples: set[str]
) -> tuple[dict[str, list[str]], dict[str, str]]:
    """In tests/test_examples.py: each example's runs-and-exits node ids (the tests named by
    SMOKE_TEST, with the ids their parametrize gives: one id per example the values name), and
    the first test function that names the example at all (the check of an example that has no
    runs-and-exits test, when the example itself is what changed)."""
    smoke: dict[str, list[str]] = {}
    first: dict[str, str] = {}
    lines = text.splitlines()
    for func in tree.body:
        if not isinstance(func, ast.FunctionDef) or not func.name.startswith("test_"):
            continue
        start = min([d.lineno for d in func.decorator_list] + [func.lineno])
        source = "\n".join(lines[start - 1 : func.end_lineno])
        for name in sorted(examples):
            if _mentions(name, source):
                first.setdefault(name, func.name)
        if not SMOKE_TEST.fullmatch(func.name):
            continue
        ids = _param_ids(func)
        for ident, strings in (
            ids if ids is not None else [("", {n for n in examples if _mentions(n, source)})]
        ):
            node = f"{EXAMPLES_TEST}::{func.name}" + (f"[{ident}]" if ident and ids else "")
            for name in sorted(strings & examples):
                smoke.setdefault(name, []).append(node)
    return smoke, first


# --- the selection -------------------------------------------------------------------------------


@dataclass
class Scope:
    everything: str | None = None
    groups: set[str] = field(default_factory=set)
    tests: set[str] = field(default_factory=set)
    docs: str | None = None
    pages: set[str] = field(default_factory=set)  # changed docs/**/*.qmd pages
    note: int = 0
    # The direct tier (classify(..., tier="direct")): the test files that use a changed unit
    # themselves, always a subset of ``tests``; what the docs chain runs on; the examples
    # whose runs-and-exits check runs, and the ones that changed.
    tier: str = "affected"
    direct: set[str] = field(default_factory=set)
    docs_own: str | None = None  # a docs file (not src/ or an example) changed: the whole chain
    docs_api: str | None = None  # src/kiln changed: the API reference alone
    examples: set[str] = field(default_factory=set)  # example files whose smoke test runs
    changed_examples: set[str] = field(default_factory=set)
    exports: list[str] = field(default_factory=list)  # core files whose change only added exports
    text: list[str] = field(default_factory=list)  # source files whose code did not change
    lonely: list[str] = field(default_factory=list)  # changed examples no test runs or names


def _reach(g: Graph, start: set[str]) -> set[str]:
    seen = set(start)
    todo = list(start)
    while todo:
        for user in g.rdeps.get(todo.pop(), ()):
            if user not in seen:
                seen.add(user)
                todo.append(user)
    return seen


def classify(
    g: Graph,
    paths: list[str],
    tier: str = "affected",
    exports: frozenset[str] = frozenset(),
    text: frozenset[str] = frozenset(),
) -> Scope:
    """What the changed paths select. ``tier`` "affected": every test the change can reach
    through the graph. "direct": also ``Scope.direct``, the test files that use the changed
    unit themselves.

    Args:
        g: The dependency graph of the checkout.
        paths: The changed paths.
        tier: "affected" or "direct".
        exports: The core files in ``paths`` whose change only adds exports: ordinary changes.
        text: The source files in ``paths`` whose code did not change (``text_of``).

    Returns:
        What the paths select.
    """
    sc = Scope(note=len(paths), tier=tier)
    if g.unparsed:
        sc.everything = f"{g.unparsed[0]} cannot be parsed here ({len(g.unparsed)} such files)"
        return sc
    if not paths:
        sc.everything = (
            "no changed paths: a gate run on a commit that matches main checks everything"
        )
        return sc
    start: set[str] = set()
    mods: set[str] = set()  # kiln modules that changed (non-core), for the direct tier
    named: set[str] = set()  # test files a changed docs, example or script path names
    for path in paths:
        if any(re.fullmatch(p, path) for p in EVERYTHING):
            sc.everything = f"{path} is shared by every test"
        elif path in text:  # the API reference is built from its docstrings; no test's subject
            sc.text.append(path)
            sc.docs = sc.docs or f"{path} changed (its docstrings feed the API reference)"
            sc.docs_api = sc.docs_api or f"{path} changed (its docstrings feed the API reference)"
        elif path.startswith("src/kiln/") or path == "src/kiln":
            _source(g, path, sc, start, mods, named, path in exports)
        elif re.fullmatch(r"tests/test_[^/]+\.py", path):
            if path in g.deps:
                start.add(path)
                named.add(path)
            if path in DOCS_CHAIN_TESTS:
                sc.docs = sc.docs or f"{path} changed"
                sc.docs_own = sc.docs_own or f"{path} changed"
        elif path.startswith("docs/"):
            sc.docs = sc.docs or f"{path} changed"
            sc.docs_own = sc.docs_own or f"{path} changed"
            if path.endswith(".py"):
                if path in g.deps:
                    start.add(path)
                    named |= _named(g, path)
                else:  # a deleted or renamed helper: what used it is gone from the graph
                    sc.everything = f"{path} is not in the checkout (deleted or renamed)"
            elif path.endswith(".qmd") and path in g.deps:
                sc.pages.add(path)
            elif not re.fullmatch(GENERATED_DOCS, path):
                # a data file (images, styles, yaml) or a page that is gone: the tests that name it
                readers = _docs_readers_of(g, path)
                start |= readers
                named |= readers
        elif path.startswith("examples/"):
            if path in g.deps:
                start.add(path)
                sc.changed_examples.add(path.rpartition("/")[2])
            else:  # a deleted or non-python file: any example may use it
                start |= {p for p in g.deps if p.startswith("examples/")}
                sc.changed_examples |= {
                    p.rpartition("/")[2] for p in g.deps if p.startswith("examples/")
                }
            named |= _named(g, path) - {EXAMPLES_TEST}  # its one-run test is picked in steps()
            sc.docs = sc.docs or f"{path} changed"
        elif re.fullmatch(DOCS_SCRIPT, path):
            sc.docs = sc.docs or f"{path} changed"
            sc.docs_own = sc.docs_own or f"{path} changed"
            if path in g.deps:
                start.add(path)
                named |= _named(g, path)
        elif path.startswith(("bench/", "scripts/")):
            if path in g.deps:
                start.add(path)
                named |= _named(g, path)
            else:
                sc.everything = f"{path} is not in the checkout (deleted?) and no rule names it"
        elif re.fullmatch(INERT, path):
            continue
        else:
            sc.everything = f"no rule names {path}"
    reached = _reach(g, start)
    sc.tests = {n for n in reached if n in g.marks}
    sc.groups = {
        g.groups[n] for n in reached if n in g.groups and n not in g.marks and n not in g.core
    }
    if tier == "direct" and not sc.everything:
        _direct(g, sc, reached, mods, named)
    return sc


def _named(g: Graph, path: str) -> set[str]:
    """The test files that name a file under docs, examples, bench or scripts."""
    if path in g.groups:  # a file the graph has a node for
        return {t for t, names in g.names.items() if path in names}
    base = path.rpartition("/")[2]  # a file the graph has no node for (a picture, a data file)
    return {t for t, text in g.texts.items() if base in text}


def _unit_closure(g: Graph, mods: set[str]) -> set[str]:
    """The modules and the modules of the same unit that use them (the renderer, and the
    ``kiln.graphics`` functions that draw through it): a test that uses those exercises the
    changed module, though it does not name it."""
    seen = set(mods)
    todo = list(mods)
    while todo:
        module = todo.pop()
        for user in g.rdeps.get(module, ()):
            if (
                user in g.tree.modules
                and user not in seen
                and user not in g.core
                and _unit(user) == _unit(module)
            ):
                seen.add(user)
                todo.append(user)
    return seen


def _direct(g: Graph, sc: Scope, reached: set[str], mods: set[str], named: set[str]) -> None:
    """Fill the direct tier's fields: see "The direct tier" in the module docstring."""
    used = _unit_closure(g, mods)
    by_use = {
        t
        for t, own in g.direct.items()
        if own & used and not any(re.fullmatch(p, t) for p in OTHER_SUBJECT)
    }
    sc.direct = (by_use | named) & sc.tests
    sc.examples = {p.rpartition("/")[2] for p in reached if p.startswith("examples/")}
    # A changed example that nothing checks (no one-run test of its own or of an example that
    # imports it, no test that names it) would select no test at all: every example's one-run
    # test runs as a group instead, and the step's reason says so.
    for name in sorted(sc.changed_examples):
        path = f"examples/{name}"
        users = {p.rpartition("/")[2] for p in _reach(g, {path}) if p.startswith("examples/")}
        if not (users & set(g.smoke) or name in g.first_test or _named(g, path) - {EXAMPLES_TEST}):
            sc.lonely.append(name)
    if sc.lonely:
        sc.examples |= set(g.smoke)


def _docs_readers_of(g: Graph, path: str) -> set[str]:
    """The tests that read a docs file the graph has no node for (a picture, a style, a yaml file,
    a page that is gone): those whose text names it, by path or by name, or for a data file by the
    folder it is in (``docs/assets/images``, for a test that globs it). A text search: it may
    select more than reads the file, and misses a path a test builds from pieces."""
    folder, _, name = path.rpartition("/")
    needles = [path, name] + ([] if path.endswith(".qmd") else [folder])
    return {t for t in g.docs_readers if any(n in g.texts[t] for n in needles if n != "docs")}


def _source(
    g: Graph,
    path: str,
    sc: Scope,
    start: set[str],
    mods: set[str],
    named: set[str],
    only_exports: bool = False,
) -> None:
    sc.docs = sc.docs or f"{path} changed (the API reference is built from src/kiln)"
    sc.docs_api = sc.docs_api or f"{path} changed (the API reference is built from src/kiln)"
    by_path = {p: m for m, p in g.tree.modules.items()}
    if path in by_path:
        module = by_path[path]
        if module in g.core and only_exports:
            sc.exports.append(path)  # a core module that only gained exports: an ordinary change
            start.add(module)
            mods.add(module)
        elif module in g.core:
            users = sorted(g.units_using().get(module, ())) or ["the window code"]
            sc.everything = f"{module} is core (used by {', '.join(users)})"
        else:
            start.add(module)
            mods.add(module)
        return
    if path.endswith(".py"):
        sc.everything = f"{path} is not a module of this checkout (deleted or renamed) and unnamed"
        return
    parts = path.split("/")  # a data file: shaders, fonts
    package = ".".join(parts[1:3]) if len(parts) > 3 else ""
    members = {
        m for m in g.tree.modules if package and (m == package or m.startswith(package + "."))
    }
    if not members:
        sc.everything = f"no rule names {path}"
        return
    start |= members - g.core
    if members & g.core:
        sc.everything = f"{path} belongs to a package with core modules"
        return
    # the direct tier: the modules that name the file (a loader), else the package's modules;
    # and the tests that name it
    base = path.rpartition("/")[2]
    stem = re.escape(base.rpartition(".")[0] or base)
    loaders = {
        m
        for m in members - g.core
        if any(base in t or re.search(rf"\b{stem}\b", t) for t in g.module_strings.get(m, ()))
    }
    mods |= loaders or (members - g.core)
    named |= _named(g, path)


def steps(g: Graph | None, sc: Scope) -> list[tuple[str, str, str, list[str]]]:
    """(step, "all"|"files"|"mark"|"reference"|"skip", reason, files) for each scoped step: the
    affected tier's five, and the direct tier's six (``perf``, and a docs ``reference`` kind)."""
    direct = sc.tier == "direct"
    if sc.everything or g is None:
        return [(s, "all", sc.everything or "", []) for s in (DIRECT_STEPS if direct else STEPS)]
    tests = sc.direct if direct else sc.tests

    def pick(marks: set[str], pattern: str = "") -> list[str]:
        return sorted(
            t for t in tests if g.marks[t] & marks and (not pattern or re.match(pattern, t))
        )

    # A changed page with a one-frame still gets its own still-frame test (and the heavy mark
    # that test carries), unless the whole test file is already selected.
    pages = sorted(p for p in sc.pages if p in g.still_pages)
    nodes = (
        [] if STILL_TEST in tests else [f"{STILL_TEST}::{STILL_FUNCTION}[{p[5:]}]" for p in pages]
    )
    if direct and EXAMPLES_TEST not in tests:
        # each example the change reaches runs once and exits;
        # one that changed and has no such test gets the first test that names it
        for name in sorted(sc.examples | sc.changed_examples):
            if name in g.smoke:
                nodes += g.smoke[name]
            elif name in sc.changed_examples and name in g.first_test:
                nodes.append(f"{EXAMPLES_TEST}::{g.first_test[name]}")
    nodes = sorted(set(nodes))
    how = "directly uses the change" if direct else "uses the change"
    how2 = "directly uses the change" if direct else "uses it"
    one_run = (
        "a changed page or example has a one-run test"
        if direct
        else "a changed page has a still-frame test"
    )
    if direct and sc.lonely:
        one_run = f"no test runs {', '.join(sc.lonely)}: every example's one-run test runs"

    rows: list[tuple[str, str, str, list[str]]] = []
    for step, marks, pattern, why in (
        ("full-gpu-slow", {"gpu", "slow"}, "", f"a gpu or slow test {how}"),
        ("gpu-heavy", {"gpu_heavy"}, "", f"a gpu_heavy test {how}"),
        ("full-audio", {"audio"}, "", f"an audio test {how}"),
        ("agents-slow", {"slow"}, r"tests/test_agents_class", f"a slow agent-class test {how2}"),
    ):
        files = pick(marks, pattern)
        if nodes and step == "full-gpu-slow":
            why = why if files else one_run
            files = sorted({*files, *nodes})
        if nodes and step == "gpu-heavy" and not files:
            rows.append((step, "mark", one_run, []))
        elif files:
            kind = "mark" if step == "gpu-heavy" else "files"
            rows.append((step, kind, why, [] if kind == "mark" else files))
        else:
            rows.append((step, "skip", f"no {step} test uses the changed paths", []))
    if not direct:
        rows.append(
            ("docs", "all", sc.docs, [])
            if sc.docs
            else ("docs", "skip", "no path feeds the docs", [])
        )
        return rows
    files = pick({"perf"})
    rows.append(
        ("docs", "all", sc.docs_own, [])
        if sc.docs_own
        else ("docs", "reference", sc.docs_api, [])
        if sc.docs_api
        else ("docs", "skip", "no docs file or src/kiln path changed", [])
    )
    rows.append(
        ("perf", "files", f"a perf test {how}", files)
        if files
        else ("perf", "skip", "no perf test uses the changed paths", [])
    )
    return rows


def render(g: Graph | None, sc: Scope, only: str | None = None) -> list[str]:
    rows = steps(g, sc)
    if only is not None:
        return [f for s, kind, _, files in rows if s == only and kind == "files" for f in files]
    lines = [f"all yes {sc.everything}" if sc.everything else f"all no {sc.note} changed paths"]
    if not sc.everything:
        lines += [f"group {name}" for name in sorted(sc.groups)]
        lines += [f"group exports-only {path}" for path in sorted(sc.exports)]
        lines += [f"group text-only {path}" for path in sorted(sc.text)]
    for step, kind, reason, files in rows:
        lines.append(
            f"skip  {step} {reason}" if kind == "skip" else f"run   {step} {kind} {reason}"
        )
        lines += [f"file  {step} {f}" for f in files]
    return lines


def _skeleton(tree: ast.Module) -> tuple[dict[tuple, set[tuple]], list[str] | None, list[str]]:
    """A module split into what an export may add to and everything else: its top-level imports
    (module and level -> the names taken), its ``__all__`` list when it is a plain list of strings,
    and the dump of every other top-level statement."""
    imports: dict[tuple, set[tuple]] = {}
    exported: list[str] | None = None
    rest: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and any(a.name == "*" for a in node.names):
            rest.append(ast.dump(node))  # a star import can rebind any name: never just an export
        elif isinstance(node, ast.ImportFrom):
            key = ("from", node.module, node.level)
            imports.setdefault(key, set()).update((a.name, a.asname) for a in node.names)
        elif isinstance(node, ast.Import):
            imports.setdefault(("import",), set()).update((a.name, a.asname) for a in node.names)
        elif (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "__all__"
            and isinstance(node.value, (ast.List, ast.Tuple))
            and all(
                isinstance(e, ast.Constant) and isinstance(e.value, str) for e in node.value.elts
            )
        ):
            exported = [e.value for e in node.value.elts]  # type: ignore[attr-defined]
        else:
            rest.append(ast.dump(node))
    return imports, exported, rest


def _subsequence(small: list[str], big: list[str]) -> bool:
    """True when ``small`` is ``big`` with names removed, in the same order."""
    it = iter(big)
    return all(name in it for name in small)


def exports_only(old: str, new: str) -> bool:
    """True when ``new`` differs from ``old`` only by additions of exports: a new top-level import,
    a name added to an existing ``from`` import, a name added to ``__all__`` (the old names all
    kept, in their order). Anything else, a removal, a rename, a reorder, a changed or added
    statement of any other kind, a file that does not parse, is False: the caller then treats the
    module as it always did (a core module selects everything).

    Args:
        old: The base commit's source of the module.
        new: The head commit's source of it.

    Returns:
        Whether ``new`` only adds exports to ``old``.
    """
    try:
        old_tree, new_tree = ast.parse(old), ast.parse(new)
    except SyntaxError:
        return False
    old_imports, old_all, old_rest = _skeleton(old_tree)
    new_imports, new_all, new_rest = _skeleton(new_tree)
    if old_rest != new_rest:
        return False
    if any(names - new_imports.get(key, set()) for key, names in old_imports.items()):
        return False
    if (old_all is None) != (new_all is None):
        return False
    return old_all is None or _subsequence(old_all, new_all or [])


def _code(text: str) -> str:
    """The module's syntax tree without its docstrings (nor comments and layout, which it lacks)."""
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if ast.get_docstring(node, clean=False) is not None:
                node.body = node.body[1:]
    return ast.dump(tree)


def text_only(old: str, new: str) -> bool:
    """True when ``new`` has the same code as ``old``: they differ at most in comments, docstrings
    and layout. A file that does not parse is False."""
    try:
        return _code(old) == _code(new)
    except SyntaxError:
        return False


def text_of(paths: list[str], repo: Path, base_tree: Path | None) -> frozenset[str]:
    """The changed source files whose code is the same in ``base_tree`` (see ``exports_of``)."""
    return _alike(paths, repo, base_tree, text_only)


def exports_of(paths: list[str], repo: Path, base_tree: Path | None) -> frozenset[str]:
    """The changed source files whose change against ``base_tree`` (the base commit's copies of
    them) is exports-only. A file missing from either tree is not: it is new, deleted or renamed.

    Args:
        paths: The changed paths, relative to the repo.
        repo: A checkout of the head commit.
        base_tree: A directory holding the base commit's copies of the changed ``src/kiln`` files,
            at the same relative paths; ``None`` for no exemption.

    Returns:
        The ``src/kiln`` paths whose change is exports-only.
    """
    return _alike(paths, repo, base_tree, exports_only)


def _alike(
    paths: list[str], repo: Path, base_tree: Path | None, same: Callable[[str, str], bool]
) -> frozenset[str]:
    """The changed source files present in both trees whose two texts pass ``same(old, new)``."""
    if base_tree is None:
        return frozenset()
    found = set()
    for path in paths:
        if not (path.startswith("src/kiln/") and path.endswith(".py")):
            continue
        old, new = base_tree / path, repo / path
        if old.is_file() and new.is_file() and same(old.read_text(), new.read_text()):
            found.add(path)
    return frozenset(found)


def static_everything(paths: list[str], exports: frozenset[str] = frozenset()) -> str | None:
    """Why the paths select everything without reading the tree, if they do.

    Args:
        paths: The changed paths.
        exports: The core files in ``paths`` whose change only adds exports (``exports_of``):
            they are not core on sight, nor are those whose code did not change (``text_of``).

    Returns:
        The reason, or ``None`` when the tree has to be read.
    """
    if not paths:
        return "no changed paths: a gate run on a commit that matches main checks everything"
    for path in paths:
        if any(re.fullmatch(p, path) for p in EVERYTHING):
            return f"{path} is shared by every test"
        if path in DECLARED_CORE_PATHS and path not in exports:
            return f"{path} is core (every test uses it)"
    return None


def select(
    repo: Path,
    paths: list[str],
    tier: str = "affected",
    exports: frozenset[str] = frozenset(),
    text: frozenset[str] = frozenset(),
) -> tuple[Graph | None, Scope]:
    """The graph (None when the paths select everything whatever it says) and the scope.

    Args:
        repo: A checkout of the head commit.
        paths: The changed paths.
        tier: "affected" or "direct" (see ``classify``).
        exports: The core files in ``paths`` whose change only adds exports (``exports_of``).
        text: The source files in ``paths`` whose code did not change (``text_of``).

    Returns:
        The dependency graph, and what the paths select.
    """
    why = static_everything(paths, exports | text)
    if why:
        return None, Scope(everything=why, note=len(paths), tier=tier)
    g = build(repo)
    return g, classify(g, paths, tier, exports, text)


# --- command line --------------------------------------------------------------------------------


def changed_paths(repo: Path, base: str, head: str) -> list[str]:
    out = subprocess.run(
        ["git", "-C", str(repo), "diff", "--no-renames", "--name-only", base, head],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return [line for line in out.splitlines() if line]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--base")
    ap.add_argument("--head")
    ap.add_argument("--paths-from", metavar="-", help="read the changed paths from stdin")
    ap.add_argument("--repo", default=str(Path(__file__).resolve().parent.parent))
    ap.add_argument("--files", metavar="STEP", help="print only this step's test files")
    ap.add_argument(
        "--tier",
        choices=TIERS,
        default="affected",
        help="affected: every test the change can reach; direct: only those that use it themselves",
    )
    ap.add_argument(
        "--base-tree",
        metavar="DIR",
        help="the base commit's copies of the changed src/kiln files: a core file whose change "
        "only adds exports (imports, __all__ names) is then an ordinary change, and a file whose "
        "code did not change (comments, docstrings) selects no test",
    )
    args = ap.parse_args(argv)
    repo = Path(args.repo)
    if args.paths_from:
        paths = [line.strip() for line in sys.stdin.read().splitlines() if line.strip()]
    elif args.base and args.head:
        paths = changed_paths(repo, args.base, args.head)
    else:
        ap.error("give --base and --head, or --paths-from -")
    base_tree = Path(args.base_tree) if args.base_tree else None
    exports, text = exports_of(paths, repo, base_tree), text_of(paths, repo, base_tree)
    g, sc = select(repo, paths, args.tier, exports, text)
    print("\n".join(render(g, sc, args.files)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
