#!/usr/bin/env python3
"""Which gate steps a commit's changed paths can affect (read by scripts/ci_local.sh).

    python3 scripts/ci_scope.py --base <sha> --head <sha> [--repo <checkout>]
    python3 scripts/ci_scope.py --paths-from - [--repo <checkout>]   # paths on stdin, one per line
    python3 scripts/ci_scope.py ... --files <step>                   # only that step's test files

``--repo`` is a checkout of the head commit (default: the repo this script is in): the
dependency facts are read from its files. Stdlib only (Python 3.9 and later), no kiln import,
about 1.5 s when it has to read the tree, none when the paths select everything on sight.

Output, one fact per line, words separated by single spaces (in zsh: ``${(f)"$(...)"}``)::

    all yes <reason>                    # everything is selected: every step below runs unscoped
    all no <N> changed paths            # or: the changed paths select the steps below
    group <name>                        # a source group the change reaches (a kiln.<sub> unit,
                                        #   examples, docs, ...), sorted; none if nothing is
    run   <step> all <reason>           # the step runs with no file restriction
    run   <step> files <reason>         # it runs on just the ``file`` lines below
    run   <step> mark <reason>          # (gpu-heavy only) the mark stays in the gate's expression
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
* Core modules select everything: the declared ones (``kiln/__init__``, ``app``, ``_state``,
  ``_window``) and every module used by five or more other units (today ``color`` and
  ``utils``). So do ``tests/conftest.py``, ``tests/_*.py``, ``pyproject.toml``, ``uv.lock``, the
  gate scripts, an empty diff, a path under ``src/kiln`` the checkout does not have (deleted,
  renamed away), a deleted ``docs/*.py`` helper, any path in a nested ``tests/`` folder, any path
  no rule below names, and any file under src, tests, examples, docs, bench or scripts that this
  Python cannot parse (it may be valid for the project's newer one: left out of the graph it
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
import re
import subprocess
import sys
from collections import defaultdict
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

    def resolve(self, module: str, name: str, depth: int = 0) -> set[str]:
        """The nodes using ``module.name`` depends on (the defining module, and the packages
        it passed through)."""
        if f"{module}.{name}" in self.modules:
            return {f"{module}.{name}"}
        found = self.reexports.get(module, {}).get(name)
        if found is None or depth > 8:
            return {module}
        target, original = found
        out = {module}
        if target == module:
            return out
        if target in self.reexports or any(m.startswith(target + ".") for m in self.modules):
            out |= self.resolve(target, original, depth + 1)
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
    facts: Facts, tr: Tree, module: str | None = None, is_pkg: bool = False, strings: bool = True
) -> set[str]:
    """The kiln modules the code behind ``facts`` uses (import, attribute, and with ``strings`` a
    dotted ``"kiln.x.y"`` string: a test's importorskip or monkeypatch target; in the package a
    module's name in a string is a lookup, not a use). A string ``"kiln.x."`` ending in a dot is
    the front of a name built at run time: it uses every module under it."""
    out: set[str] = set()
    env: dict[str, str] = {}  # a name bound to a kiln module or package
    for node in facts.imports:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name in tr.modules:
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
                out.update(tr.resolve(base, alias.name))
                if f"{base}.{alias.name}" in tr.modules:
                    env[alias.asname or alias.name] = f"{base}.{alias.name}"
    for text in facts.strings:
        if not text.startswith(PKG + "."):
            continue
        # importlib.import_module(f"kiln.sound.fxc.{name}"): the front, "kiln.sound.fxc."
        if re.fullmatch(rf"{PKG}(\.\w+)+\.", text):
            out.update(m for m in tr.modules if m.startswith(text))
        elif strings and re.fullmatch(rf"{PKG}(\.\w+)+", text):
            _walk(PKG, text.split(".")[1:], tr, out)
    for node in facts.attrs:
        chain: list[str] = []
        cur: ast.expr = node
        while isinstance(cur, ast.Attribute):
            chain.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name) and cur.id in env:
            _walk(env[cur.id], chain[::-1], tr, out)
    return out


def _walk(module: str, attrs: list[str], tr: Tree, out: set[str]) -> None:
    for attr in attrs:
        if module not in tr.modules:
            return
        out.update(tr.resolve(module, attr))
        if f"{module}.{attr}" not in tr.modules:
            return
        module = f"{module}.{attr}"


_QMD_FROM = re.compile(r"^\s*from\s+(kiln[\w.]*)\s+import\s+(\([^)]*\)|[^\n]*)", re.M)
_QMD_ATTR = re.compile(r"\bkiln((?:\.[A-Za-z_]\w*)+)")


def uses_in_text(text: str, tr: Tree) -> set[str]:
    """The same, for a page's prose and code (a regex scan: it may over-select, never under)."""
    out: set[str] = set()
    for base, names in _QMD_FROM.findall(text):
        for name in re.findall(r"[A-Za-z_]\w*", names):
            if base in tr.modules:
                out.update(tr.resolve(base, name))
    for chain in _QMD_ATTR.findall(text):
        _walk(PKG, chain.strip(".").split("."), tr, out)
    return out


# --- the graph -----------------------------------------------------------------------------------


def _fixtures(tree: ast.Module, tr: Tree) -> dict[str, set[str]]:
    """Each non-autouse fixture in conftest.py -> the kiln modules its body uses."""
    out: dict[str, set[str]] = {}
    for node in tree.body:
        if not isinstance(node, ast.FunctionDef):
            continue
        marks = [ast.unparse(d) for d in node.decorator_list]
        if any("fixture" in m for m in marks) and not any("autouse" in m for m in marks):
            out[node.name] = uses(scan(node), tr)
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
                add(rel, uses(scan(tree), tr) if tree else set())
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
    conftest = repo / "tests" / "conftest.py"
    if conftest.is_file() and (ctree := _parse(conftest, repo, bad)):
        fixtures = _fixtures(ctree, tr)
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
    for rel, found in test_facts.items():
        deps = uses(found, tr)
        for text in found.strings:  # a snippet a test runs in a subprocess
            if "kiln" in text and "import " in text:
                try:
                    deps |= uses(scan(ast.parse(text)), tr)
                except (SyntaxError, ValueError, RecursionError):  # newer syntax: read it as text
                    deps |= uses_in_text(text, tr)
        names = found.args | found.strings
        for fixture, fdeps in fixtures.items():
            if fixture in names:
                deps |= fdeps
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
    for rel in helpers.values():
        if rel not in g.deps:
            tree = _parse(repo / rel, repo, bad)
            # conftest's autouse fixtures import sound lazily and act only when it is loaded:
            # they are not a use by every test that imports a helper from it
            add(rel, uses(scan(tree), tr) if tree and rel != "tests/conftest.py" else set())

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


# --- the selection -------------------------------------------------------------------------------


@dataclass
class Scope:
    everything: str | None = None
    groups: set[str] = field(default_factory=set)
    tests: set[str] = field(default_factory=set)
    docs: str | None = None
    pages: set[str] = field(default_factory=set)  # changed docs/**/*.qmd pages
    note: int = 0


def _reach(g: Graph, start: set[str]) -> set[str]:
    seen = set(start)
    todo = list(start)
    while todo:
        for user in g.rdeps.get(todo.pop(), ()):
            if user not in seen:
                seen.add(user)
                todo.append(user)
    return seen


def classify(g: Graph, paths: list[str]) -> Scope:
    sc = Scope(note=len(paths))
    if g.unparsed:
        sc.everything = f"{g.unparsed[0]} cannot be parsed here ({len(g.unparsed)} such files)"
        return sc
    if not paths:
        sc.everything = (
            "no changed paths: a gate run on a commit that matches main checks everything"
        )
        return sc
    start: set[str] = set()
    for path in paths:
        if any(re.fullmatch(p, path) for p in EVERYTHING):
            sc.everything = f"{path} is shared by every test"
        elif path.startswith("src/kiln/") or path == "src/kiln":
            _source(g, path, sc, start)
        elif re.fullmatch(r"tests/test_[^/]+\.py", path):
            if path in g.deps:
                start.add(path)
            if path in DOCS_CHAIN_TESTS:
                sc.docs = sc.docs or f"{path} changed"
        elif path.startswith("docs/"):
            sc.docs = sc.docs or f"{path} changed"
            if path.endswith(".py"):
                if path in g.deps:
                    start.add(path)
                else:  # a deleted or renamed helper: what used it is gone from the graph
                    sc.everything = f"{path} is not in the checkout (deleted or renamed)"
            elif path.endswith(".qmd") and path in g.deps:
                sc.pages.add(path)
            elif not re.fullmatch(GENERATED_DOCS, path):
                # a data file (images, styles, yaml) or a page that is gone: the tests that name it
                start |= _docs_readers_of(g, path)
        elif path.startswith("examples/"):
            if path in g.deps:
                start.add(path)
            else:  # a deleted or non-python file: any example may use it
                start |= {p for p in g.deps if p.startswith("examples/")}
            sc.docs = sc.docs or f"{path} changed"
        elif re.fullmatch(DOCS_SCRIPT, path):
            sc.docs = sc.docs or f"{path} changed"
            if path in g.deps:
                start.add(path)
        elif path.startswith(("bench/", "scripts/")):
            if path in g.deps:
                start.add(path)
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
    return sc


def _docs_readers_of(g: Graph, path: str) -> set[str]:
    """The tests that read a docs file the graph has no node for (a picture, a style, a yaml file,
    a page that is gone): those whose text names it, by path or by name, or for a data file by the
    folder it is in (``docs/assets/images``, for a test that globs it). A text search: it may
    select more than reads the file, and misses a path a test builds from pieces."""
    folder, _, name = path.rpartition("/")
    needles = [path, name] + ([] if path.endswith(".qmd") else [folder])
    return {t for t in g.docs_readers if any(n in g.texts[t] for n in needles if n != "docs")}


def _source(g: Graph, path: str, sc: Scope, start: set[str]) -> None:
    sc.docs = sc.docs or f"{path} changed (the API reference is built from src/kiln)"
    by_path = {p: m for m, p in g.tree.modules.items()}
    if path in by_path:
        module = by_path[path]
        if module in g.core:
            users = sorted(g.units_using().get(module, ())) or ["the window code"]
            sc.everything = f"{module} is core (used by {', '.join(users)})"
        else:
            start.add(module)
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
    else:
        start |= members - g.core
        if members & g.core:
            sc.everything = f"{path} belongs to a package with core modules"


def steps(g: Graph | None, sc: Scope) -> list[tuple[str, str, str, list[str]]]:
    """(step, "all"|"files"|"skip", reason, files) for each scoped step."""
    if sc.everything or g is None:
        return [(s, "all", sc.everything or "", []) for s in STEPS]

    def pick(marks: set[str], pattern: str = "") -> list[str]:
        return sorted(
            t for t in sc.tests if g.marks[t] & marks and (not pattern or re.match(pattern, t))
        )

    # A changed page with a one-frame still gets its own still-frame test (and the heavy mark
    # that test carries), unless the whole test file is already selected.
    pages = sorted(p for p in sc.pages if p in g.still_pages)
    nodes = (
        []
        if STILL_TEST in sc.tests
        else [f"{STILL_TEST}::{STILL_FUNCTION}[{p[5:]}]" for p in pages]
    )

    rows: list[tuple[str, str, str, list[str]]] = []
    for step, marks, pattern, why in (
        ("full-gpu-slow", {"gpu", "slow"}, "", "a gpu or slow test uses the change"),
        ("gpu-heavy", {"gpu_heavy"}, "", "a gpu_heavy test uses the change"),
        ("full-audio", {"audio"}, "", "an audio test uses the change"),
        ("agents-slow", {"slow"}, r"tests/test_agents_class", "a slow agent-class test uses it"),
    ):
        files = pick(marks, pattern)
        if nodes and step == "full-gpu-slow":
            why = why if files else "a changed page has a still-frame test"
            files = sorted({*files, *nodes})
        if nodes and step == "gpu-heavy" and not files:
            rows.append((step, "mark", "a changed page has a still-frame test", []))
        elif files:
            kind = "mark" if step == "gpu-heavy" else "files"
            rows.append((step, kind, why, [] if kind == "mark" else files))
        else:
            rows.append((step, "skip", f"no {step} test uses the changed paths", []))
    rows.append(
        ("docs", "all", sc.docs, []) if sc.docs else ("docs", "skip", "no path feeds the docs", [])
    )
    return rows


def render(g: Graph | None, sc: Scope, only: str | None = None) -> list[str]:
    rows = steps(g, sc)
    if only is not None:
        return [f for s, kind, _, files in rows if s == only and kind == "files" for f in files]
    lines = [f"all yes {sc.everything}" if sc.everything else f"all no {sc.note} changed paths"]
    if not sc.everything:
        lines += [f"group {name}" for name in sorted(sc.groups)]
    for step, kind, reason, files in rows:
        lines.append(
            f"skip  {step} {reason}" if kind == "skip" else f"run   {step} {kind} {reason}"
        )
        lines += [f"file  {step} {f}" for f in files]
    return lines


def static_everything(paths: list[str]) -> str | None:
    """Why the paths select everything without reading the tree, if they do."""
    if not paths:
        return "no changed paths: a gate run on a commit that matches main checks everything"
    for path in paths:
        if any(re.fullmatch(p, path) for p in EVERYTHING):
            return f"{path} is shared by every test"
        if path in DECLARED_CORE_PATHS:
            return f"{path} is core (every test uses it)"
    return None


def select(repo: Path, paths: list[str]) -> tuple[Graph | None, Scope]:
    """The graph (None when the paths select everything whatever it says) and the scope."""
    why = static_everything(paths)
    if why:
        return None, Scope(everything=why, note=len(paths))
    g = build(repo)
    return g, classify(g, paths)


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
    args = ap.parse_args(argv)
    repo = Path(args.repo)
    if args.paths_from:
        paths = [line.strip() for line in sys.stdin.read().splitlines() if line.strip()]
    elif args.base and args.head:
        paths = changed_paths(repo, args.base, args.head)
    else:
        ap.error("give --base and --head, or --paths-from -")
    g, sc = select(repo, paths)
    print("\n".join(render(g, sc, args.files)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
