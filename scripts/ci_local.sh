#!/bin/zsh
# Runs Kiln's CI on this Mac, on the exact commit, in a clean checkout.
#
# GitHub Actions stopped running when the repo went private (2026-10-16: the free plan's
# minutes ran out), so this is the merge gate instead. It repeats what the three workflows
# check, step for step:
#   ci.yml              ruff, pyright, the GL-free tests (type-checked on 3.13; on 3.11 all
#                       collected, the `kiln_messages` ones run unchecked; --full also runs
#                       the whole selection on 3.11 unchecked), the API map, the Python
#                       version and the build, on Python 3.11 and 3.13
#   ci-agents-slow.yml  the slow agent-class tests, on Python 3.13
#   docs.yml            the API reference, every page rendered from its frozen output, the
#                       gallery tests
# What CI adds over a run in your own checkout is a clean one: the commit is checked out
# into a checkout reset to it (untracked files removed), so nothing uncommitted can make it pass, and
# every environment is installed from uv.lock (`uv sync --locked`), which also fails when the
# lock is out of date. A docs page whose .qmd changed without a local re-render is re-run by
# Quarto; GitHub's runners can't open a window, so CI failed there. This Mac can, so instead
# a render that changes any _freeze file fails the docs step.
#
# The test steps print a `WARN  slow test:` line for each test that isn't marked `slow` and took
# over a second, unless tests/over_one_second.py allows it. In `tests-checked-3.13` (the logs that
# allow-list was built from) a test over 1.5 s also fails the step, as a `SLOW  test:` line.
#
#   scripts/ci_local.sh                  # check HEAD
#   scripts/ci_local.sh 1a2b3c4          # check another commit
#   scripts/ci_local.sh --full           # also the gpu, audio and slow tests: the one
#                                        # full-suite run a PR needs (KILN_BACKGROUND=1). The
#                                        # costly `gpu_heavy` tests run only when the commit
#                                        # changes graphics paths against main; otherwise the
#                                        # gpu smoke set (gpu and not gpu_heavy) stands in. The
#                                        # slow agent-class tests (`agents_slow`) likewise run, as
#                                        # their own parallel step, only when it changes agents code
#   scripts/ci_local.sh --all            # --full, and the slow agent-class tests and the gpu_heavy
#                                        # tests even if no agent or graphics code changed, and the
#                                        # long forms (`-m long`) of the tests the other steps run
#                                        # in a short form
#   scripts/ci_local.sh --post           # and record the result on GitHub as the `local-ci`
#                                        # status of the commit, which `gh pr checks` shows
#   scripts/ci_local.sh --skip-docs      # leave out the docs step
#   scripts/ci_local.sh --docs-only      # only the docs step
#   scripts/ci_local.sh --plan [...]     # what the same arguments would run, then exit: one line per
#                                        # step, `run   <step>` or `skip  <step> (<reason>)`, in order.
#                                        # Reads git only (the commit, its merge base with origin/main,
#                                        # the changed paths): no lock, no checkout, no install, no
#                                        # test, so it is safe while another run holds the checkout
#
# It prints one line per step and `LOCAL CI PASSED <sha> in <N> s` at the end (N: the run's wall
# time in seconds), and exits nonzero on the first failure, naming the step and its log. Logs
# stay in $KILN_CI_LOGS (default ~/.cache/kiln-ci/<sha>); the checkout stays at
# ~/Library/Caches/kiln-ci/checkout for the next run.
set -euo pipefail

self=$0
root=${0:A:h:h}
full=0
post=0
docs=1
tests=1
all=0
plan=0
workers=${KILN_CI_WORKERS:-6}
rev=HEAD

usage() {
  print -u2 "usage: $self [--full] [--all] [--post] [--plan] [--skip-docs | --docs-only] [COMMIT]"
  exit 2
}

while (( $# )); do
  case $1 in
    --full) full=1 ;;
    --post) post=1 ;;
    --skip-docs) docs=0 ;;
    --docs-only) tests=0 ;;
    --all) all=1 ;;
    --plan) plan=1 ;;
    -h|--help) usage ;;
    -*) usage ;;
    *) rev=$1 ;;
  esac
  shift
done

if (( all )); then full=1; fi  # --all is --full with no path rule narrowing it
gate_start=$SECONDS
sha=$(git -C "$root" rev-parse --verify "$rev^{commit}")
short=${sha[1,7]}
# What the commit's changed paths (against main) select, decided here once: --plan prints it and
# the run acts on it, so the two cannot disagree. The merge base is read from $root, whose refs
# the checkout shares.
# No answer to "what changed" must never read as "nothing changed": without a merge base (no
# origin/main here), or for a root commit, every path rule is off and everything runs. A commit
# already on main (a re-check after a merge) is compared with its parent: its own changes.
unscoped=""
if base=$(git -C "$root" merge-base "$sha" origin/main 2>/dev/null); then
  if [[ $base == $sha ]]; then
    base=$(git -C "$root" rev-parse --verify -q "$sha^") || { base=$sha; unscoped="a root commit: nothing to compare it with"; }
  fi
else
  base=$sha
  unscoped="no merge base with origin/main"
fi
changed=$(git -C "$root" diff --name-only "$base" "$sha" || true)  # a variable, not a pipe: grep -q's early exit gives pipefail a 141
# The slow agent-class tests (ci-agents-slow.yml ran them nightly and when the agents changed).
agents_slow=0
if (( all )) || [[ -n $unscoped ]] || grep -qE '^(src/kiln/agents/|tests/test_agents_class|tests/_class_helpers.py|tests/conftest.py|pyproject.toml|uv.lock)' <<<"$changed"; then
  agents_slow=1
fi
# The gpu_heavy tests (every-example renders, doc still frames, texture churn) cost most of the
# gpu minutes: they run when the commit touches graphics code, as agents-slow does for agents.
gpu_heavy=0
if (( all )) || [[ -n $unscoped ]] || grep -qE '^(src/kiln/graphics/|src/kiln/gui/|src/kiln/_window\.py|src/kiln/video\.py|tests/test_image\.py|tests/test_examples\.py|examples/|tests/conftest\.py|pyproject\.toml|uv\.lock)|\.(glsl|vert|frag)$' <<<"$changed"; then
  gpu_heavy=1
fi
if (( post && ! plan )); then  # the statuses API answers 422 for a commit GitHub doesn't have: say so first
  repo=$(cd "$root" && gh repo view --json nameWithOwner -q .nameWithOwner) \
    || { print -u2 -- "--post: can't ask GitHub which repo this is (gh failed)"; exit 1; }
  gh api "repos/$repo/commits/$sha" >/dev/null \
    || { print -u2 -- "--post: GitHub can't show commit $short in $repo (gh's reason above); push it first, or leave out --post"; exit 1; }
fi
logs=${KILN_CI_LOGS:-$HOME/.cache/kiln-ci}/$short
# One checkout, kept at a fixed path and reset to the commit each run, not a new one per run:
# numba keys its caches on a source file's path and modification time, so a fresh checkout
# compiles everything cold (about 20 s per pytest call, more for the agent classes). `git
# checkout` rewrites only the files that differ, and `git clean` removes everything untracked
# but the environments, which `uv sync --locked` puts back exactly. One run at a time: a lock.
# The checkout is outside ~/.cache: Quarto renders nothing, silently, for a project inside a
# hidden folder (checked 2026-10-17).
cache=${KILN_CI_LOGS:-$HOME/.cache/kiln-ci}
work=${KILN_CI_CHECKOUT:-$HOME/Library/Caches/kiln-ci/checkout}
# The lock sits beside the checkout it protects (one root, not two overrides that can disagree).
# It holds the pid of the run; a lock whose pid is dead (a run killed hard) is taken over.
lock=$work.lock

post_status() {  # state, description
  (( post && ! plan )) || return 0
  local repo
  repo=$(cd "$root" && gh repo view --json nameWithOwner -q .nameWithOwner)
  gh api "repos/$repo/statuses/$sha" -f state="$1" -f context=local-ci -f description="$2" >/dev/null
}

skip() {  # name, reason: a step this commit leaves out; the run says so as --plan does
  print "skip  $1 ($2)"
}

left_out() {  # name, reason: a step the flags leave out; only --plan lists these
  (( plan )) && skip "$@"
  return 0
}

step() {  # name, command...: runs one step, quietly, logging to $logs/<name>.log (--plan: lists it)
  local name=$1; shift
  if (( plan )); then
    print "run   $name"
    return 0
  fi
  local log="$logs/$name.log"
  local start=$SECONDS
  local ok=1
  "$@" >"$log" 2>&1 || ok=0
  # The creep guard (tests/_slow_report.py, on with KILN_SLOW_REPORT): one line per test that
  # isn't marked `slow`, isn't in tests/over_one_second.py, and took over a second. WARN lines
  # never fail a step; FAIL lines (KILN_SLOW_REPORT=fail, set on one step) do, and are repeated
  # here, where a long failure tail would hide them.
  local slow
  slow=$(grep -h '^SLOW-REPORT FAIL ' "$log" | sed 's/^SLOW-REPORT FAIL /SLOW  test: /' || true)
  if (( ok )); then
    print "ok    $name ($(( SECONDS - start )) s)"
    grep -h '^SLOW-REPORT WARN ' "$log" | sed 's/^SLOW-REPORT WARN /WARN  slow test: /' || true
  else
    print "FAIL  $name ($(( SECONDS - start )) s): see $log"
    [[ -z $slow ]] || print -r -- "$slow"
    tail -n 25 "$log" | sed 's/^/      /'
    post_status failure "$name failed on this Mac"
    exit 1
  fi
}

if (( plan )); then
  # Nothing below the next `fi` that touches $logs, $work or the lock runs: only `step`, `skip`
  # and the prints say what would.
  print "plan for $short (against ${base[1,7]}; $(print -r -- "$changed" | grep -c . || true) changed paths)"
  [[ -z $unscoped ]] || print "note  $unscoped: every path rule is off, everything runs"
else
  mkdir -p "$logs" "${work:h}" "$cache"
  if ! mkdir "$lock" 2>/dev/null; then
    holder=$(cat "$lock/pid" 2>/dev/null || true)
    if [[ -n $holder ]] && ! kill -0 "$holder" 2>/dev/null; then
      print "note: removing the stale lock $lock (process $holder is gone)"
      rm -rf "$lock"
      mkdir "$lock" 2>/dev/null || { print -u2 "another local CI run took $lock"; exit 1; }
    else
      print -u2 "another local CI run holds $lock (if none is running, remove it)"
      exit 1
    fi
  fi
  print -r -- $$ >"$lock/pid"
  # zsh skips the EXIT trap on a signal's default death: route them through exit.
  trap 'rm -rf "$lock"' EXIT
  trap 'exit 143' TERM
  trap 'exit 130' INT
  trap 'exit 129' HUP

  if [[ -n $(git -C "$root" status --porcelain) && $rev == HEAD ]]; then
    print "note: uncommitted changes in $root are not tested; only commit $short is"
  fi

  print "local CI for $short in $work (logs: $logs)"
  [[ -z $unscoped ]] || print "note  $unscoped: every path rule is off, everything runs"
  if git -C "$work" rev-parse --git-dir >/dev/null 2>&1; then
    git -C "$work" checkout --detach --force --quiet "$sha"
    git -C "$work" clean -ffdxq -e '/.venv-*'
  else
    rm -rf "$work"
    git -C "$root" worktree prune
    git -C "$root" worktree add --detach --quiet "$work" "$sha"
  fi
  cd "$work"
  [[ $(git rev-parse HEAD) == "$sha" && -z $(git status --porcelain) ]] || {
    print -u2 "the checkout at $work isn't a clean $short"; exit 1; }
fi

# ci.yml. One environment per Python, side by side, so neither re-syncs the other. 3.13 runs
# the GL-free tests type-checked, in $workers processes, a file to each (so tests that share a
# module's state stay together). 3.11 runs them unchecked, which is how sketches run and the
# only way Kiln's own messages for a wrong type are reached; but only the tests marked
# `kiln_messages` mean something there, so 3.11 collects the whole selection (every test file
# imports and parametrizes on 3.11) and runs just those. The `perf` timing guards run alone
# after, on both. With --full, 3.11 also runs the whole selection unchecked (as CI did), so per
# PR every GL-free test still runs on 3.11 once, in the mode sketches run in.
ci="not gpu and not audio and not slow"
if (( tests )); then
  export KILN_SLOW_REPORT=1  # the tests' creep guard: names any non-slow test over 1 s (reports only)
  for py in 3.13 3.11; do
    # Numba's caches outlive the run, one per Python: a cold cache costs every
    # gate about 2 minutes of compiling. A cache built from other sources is never used, as
    # numba keys it on the source file and Kiln on its layout stamp.
    export UV_PYTHON=$py UV_PROJECT_ENVIRONMENT="$work/.venv-$py" \
      NUMBA_CACHE_DIR="${KILN_CI_LOGS:-$HOME/.cache/kiln-ci}/numba-$py"
    step "install-$py" uv sync --locked --all-extras  # every extra the commit has
    step "python-$py" uv run --no-sync python -c \
      "import sys; assert f'{sys.version_info[0]}.{sys.version_info[1]}' == '$py', sys.version"
    if [[ $py == 3.13 ]]; then
      step lint uv run --no-sync ruff check src tests scripts examples
      step format uv run --no-sync ruff format --check src tests scripts examples
      step types uv run --no-sync pyright src
      step api-map uv run --no-sync python scripts/check_api_map.py
      mode=(checked env KILN_TYPECHECK=1)
    else
      mode=(unchecked env KILN_TYPECHECK=0)
    fi
    # Compile the sound engine once, here, in this environment: six xdist workers would otherwise
    # each compile it inside their first sound test (about 20 s each), and the creep guard
    # would name those tests. Importing _engine and rendering once covers what the tests load.
    # The tessellation kernels likewise: the first shape test to load them would compile them.
    step "warm-$py" "${(@)mode[2,-1]}" env KILN_AUDIO=offline uv run --no-sync python -c \
      "import kiln; kiln.Synth(); from kiln.sound import _engine, offline; offline.render(0.05)
from kiln.graphics import _tessellate_kernels; _tessellate_kernels.warm_up()"
    # The agents' cached kernels (Fluid, FlowField, Field): after a change to kiln/agents the
    # first test to step one compiles them, 6-14 s, on whichever worker gets there first.
    step "warm-agents-$py" "${(@)mode[2,-1]}" env KILN_AUDIO=offline uv run --no-sync python \
      scripts/warm_agents.py
    if [[ $py == 3.13 ]]; then
      # The classes the agents tests define compile on their first run, and again after any change
      # to kiln/agents (numba's key holds that code's source): 1-2 s each, which the creep guard
      # below would name. A class can only be warmed as its test defines it, so one pass over those
      # tests (the guard off), when their sources are not the ones the cache was last warmed for.
      stamp="$NUMBA_CACHE_DIR/agents-tests.stamp"
      if (( plan )); then  # whether the cache is stale is known only in the checkout
        print "run   warm-classes-$py (only if the agents tests' numba cache is stale)"
      else
        key=$(git ls-files -s src/kiln/agents 'tests/test_agents*.py' tests/_class_helpers.py \
          tests/conftest.py pyproject.toml uv.lock | shasum)
        if [[ $(cat "$stamp" 2>/dev/null) != $key ]]; then
          rm -f "$stamp"  # a failed pass leaves the cache half rewritten: no stamp until one passes
          step "warm-classes-$py" "${(@)mode[2,-1]}" env KILN_SLOW_REPORT=0 uv run --no-sync pytest -q \
            -m "$ci and not perf" -n "$workers" --dist loadfile tests/test_agents*.py
          print -r -- "$key" >"$stamp"
        fi
      fi
      # Only this step fails on a new slow test: the allow-list was built from its logs.
      step "tests-${mode[1]}-$py" "${(@)mode[2,-1]}" env KILN_SLOW_REPORT=fail uv run --no-sync pytest -q \
        -m "$ci and not perf" -n "$workers" --dist loadfile
    else
      step "collect-$py" "${(@)mode[2,-1]}" uv run --no-sync pytest -q --collect-only \
        -m "$ci and not perf"
      step "tests-${mode[1]}-$py" "${(@)mode[2,-1]}" uv run --no-sync pytest -q \
        -m "$ci and not perf and kiln_messages" -n "$workers" --dist loadfile
      if (( full )); then
        step "tests-all-unchecked-$py" "${(@)mode[2,-1]}" uv run --no-sync pytest -q \
          -m "$ci and not perf and not kiln_messages" -n "$workers" --dist loadfile
      else
        left_out "tests-all-unchecked-$py" "needs --full"
      fi
    fi
    step "perf-$py" "${(@)mode[2,-1]}" uv run --no-sync pytest -q -m "$ci and perf"
  done
  step build uv build --wheel --out-dir "$work/dist"
  # ci-agents-slow.yml ran these nightly and when the agents changed; here, when the commit
  # changes them against main (or with --all), with or without --full: the full gpu/slow step
  # below leaves exactly this set out (`agents_slow`, marked by tests/conftest.py).
  if (( agents_slow )); then
    # On 3.13, as ci-agents-slow.yml ran them (the loop above ends on 3.11).
    step agents-slow env UV_PYTHON=3.13 UV_PROJECT_ENVIRONMENT="$work/.venv-3.13" \
      NUMBA_CACHE_DIR="${KILN_CI_LOGS:-$HOME/.cache/kiln-ci}/numba-3.13" \
      uv run --no-sync pytest -q -m agents_slow -n "$workers" --dist loadfile tests/test_agents_class*.py
  else
    skip agents-slow "no agent changes against main; --all runs it"
  fi
else
  left_out tests "--docs-only"
fi

# docs.yml: the reference, then every page from its frozen output. A page Quarto had to run
# again rewrites its _freeze, which CI's runners couldn't have done: that fails here.
if (( docs )); then
  export UV_PYTHON=3.11 UV_PROJECT_ENVIRONMENT="$work/.venv-docs"
  step docs-install uv sync --locked --extra sound --extra video --group docs
  step docs-reference zsh -c 'cd docs && rm -f reference/*.qmd(N) && uv run --no-sync quartodoc build'
  step docs-render zsh -c 'cd docs && KILN_BACKGROUND=1 KILN_CAMERA=none uv run --no-sync quarto render'
  if (( plan )); then
    print "run   docs-site"
    print "run   docs-freeze"
  else
    missing=()
    for q in $(git ls-files 'docs/*.qmd' | grep -v '/_'); do  # each authored page's own HTML
      [[ -f docs/_site/${${q#docs/}%.qmd}.html ]] || missing+=$q
    done
    built=$(find docs/_site -name '*.html' 2>/dev/null | wc -l | tr -d ' ')
    if [[ ! -f docs/_site/index.html ]] || (( ${#missing} )); then
      print "FAIL  docs-site: the render has no HTML for: ${missing[*]}"
      post_status failure "docs render incomplete"
      exit 1
    fi
    print "ok    docs-site ($built pages)"
    stale=$(git status --porcelain -- docs/_freeze docs/objects.json)
    if [[ -n $stale ]]; then
      print "FAIL  docs-freeze: these generated files are stale (pages Quarto re-ran, or the"
      print "      API index quartodoc rewrote); re-render in your checkout and commit them:"
      print -- "$stale" | sed 's/^/      /'
      post_status failure "stale docs _freeze"
      exit 1
    fi
    print "ok    docs-freeze (every page rendered from its frozen output)"
  fi
  step docs-media zsh -c 'set -e; cd docs && for d in media tutorials/media assets; do
      mkdir -p "_site/$d"; cp -R "$d/." "_site/$d/"; done'
  step docs-gallery uv run --no-sync pytest -q tests/test_docs_gallery.py
else
  left_out docs "--skip-docs"
fi

# What GitHub's runners can't do: windows, the audio device, the slow tests. This is the one
# full-suite run a PR needs: with the steps above it covers every test, and the GL-free ones
# don't run again. Serial: these open windows and measure time.
if (( full )); then
  export UV_PYTHON=3.13 UV_PROJECT_ENVIRONMENT="$work/.venv-full" \
    NUMBA_CACHE_DIR="${KILN_CI_LOGS:-$HOME/.cache/kiln-ci}/numba-3.13"
  step full-install uv sync --locked --all-extras --group docs
  # The slow agent-class tests are the agents-slow step's (above), not this one's.
  gpu_mark="(gpu or slow) and not audio"
  # Left out when the agents-slow step ran them, and when they aren't due (no agent changes).
  if (( tests )) || (( ! agents_slow )); then gpu_mark+=" and not agents_slow"; fi
  if (( gpu_heavy )); then
    print "run   gpu-heavy"
  else
    gpu_mark+=" and not gpu_heavy"
    skip gpu-heavy "no graphics changes against main; --all runs it"
  fi
  step full-gpu-slow env KILN_BACKGROUND=1 KILN_TEST_TAILS=1 uv run --no-sync pytest -q -m "$gpu_mark" --durations=40
  step full-audio env KILN_BACKGROUND=1 uv run --no-sync pytest -q -m audio --durations=15
  # The long forms of tests that have a short one in the steps above (the mark `long`, left out
  # of every other selection): after the audio step, serial, as those tests were when whole.
  if (( all )); then
    step full-long env KILN_BACKGROUND=1 uv run --no-sync pytest -q -m long --durations=10
  else
    skip full-long "the long forms of the trimmed tests; --all runs them"
  fi
else
  for name in full-install full-gpu-slow full-audio full-long; do left_out $name "needs --full"; done
fi

if (( plan )); then exit 0; fi
total=$(( SECONDS - gate_start ))
summary="passed on this Mac"
(( full )) && summary+=" (full suite)"
post_status success "$summary in $total s"
print "LOCAL CI PASSED $sha in $total s"
