#!/bin/zsh
# Kiln's merge gate: the checks, on this Mac, on the exact commit, in a clean checkout.
#
#   scripts/ci_local.sh [COMMIT]   # the gate (default: HEAD)
#   scripts/ci_local.sh --all      # every test, whatever changed, with the speed checks, the long
#                                  # forms (-m long) and the windowless tests again on Python 3.11
#   scripts/ci_local.sh --timing   # only the speed checks: run it when the Mac is quiet
#   scripts/ci_local.sh --plan     # what would run, without running it
#   scripts/ci_local.sh --fresh    # run again what already passed on this commit
#   scripts/ci_local.sh --post     # record the result on GitHub as the commit's `local-ci` status
#
# Always run: lint, format, types, the API map, the windowless tests on 3.13, the import and
# collection of every test on 3.11, the docs (a stale _freeze or API index fails), the build.
# The window, audio and slow agent-class tests run when `select_tests` below says so, by the
# folder of each changed file: that function is the whole rule. GitHub's runners have no OpenGL,
# so those tests run nowhere else.
#
# The windowless steps run side by side, the build, window and audio tests after them. A step
# that passed on a commit is not run again on it. The first failure stops everything and names
# its log. Ends with `LOCAL CI PASSED <sha> in <N> s (<what ran>)`.
#
# KILN_CI_WORKERS (default 6) and KILN_CI_GPU_WORKERS (default 3) set the pytest workers;
# KILN_CI_LOGS (default ~/.cache/kiln-ci) holds the logs, KILN_CI_CHECKOUT the checkout.
set -euo pipefail
zmodload zsh/system  # zsystem flock: one chain prints at a time
setopt NO_BG_NICE    # background jobs would otherwise yield to every other process on the Mac

root=${0:A:h:h}
all=0 timing=0 plan=0 fresh=0 post=0 rev=HEAD
while (( $# )); do
  case $1 in
    --all) all=1 ;;
    --timing) timing=1 ;;
    --plan) plan=1 ;;
    --fresh) fresh=1 ;;
    --post) post=1 ;;
    -*) print -u2 "usage: $0 [--all | --timing] [--plan] [--fresh] [--post] [COMMIT]"; exit 2 ;;
    *) rev=$1 ;;
  esac
  shift
done
if (( all && timing )); then print -u2 "--all already runs the speed checks"; exit 2; fi
workers=${KILN_CI_WORKERS:-6}
gpu_workers=${KILN_CI_GPU_WORKERS:-3}
sha=$(git -C "$root" rev-parse --verify "$rev^{commit}")
short=${sha[1,7]}

# --- which tests a change needs ---------------------------------------------------------------

gpu=0 audio=0 agents=0  # 1: the whole group runs
why=""                  # why everything runs, when it does
picked=()               # test files that run even where their group doesn't

everything() { why=${why:-$1}; gpu=1 audio=1 agents=1; }
naming() { git -C "$root" grep -lE "$1" "$sha" -- 'tests/test_*.py' | sed 's/^[^:]*://' || true; }

select_tests() {  # changed path...
  local p
  (( $# )) || everything "no changed paths"
  for p in "$@"; do
    case $p in
      tests/test_*.py) if git -C "$root" cat-file -e "$sha:$p" 2>/dev/null; then picked+=$p; fi ;;
      docs/*.py) picked+=(${(f)"$(naming docs)"}) ;;
      docs/*) picked+=(${(M)${(f)"$(naming docs)"}:#tests/test_docs_*}) ;;
      examples/*) picked+=(${(f)"$(naming 'examples?\b|EXAMPLES|load_example')"}) ;;
      .github/*|*.md|LICENSE*|NOTICE|.gitignore|scripts/docs_*|scripts/render_*) ;;
      src/kiln/sound/*) gpu=1 audio=1 ;;
      src/kiln/graphics/*|src/kiln/gui/*) gpu=1 ;;
      *) everything "$p changed" ;;
    esac
  done
  picked=(${(u)picked})
}

# A commit already on main is compared with its parent. No answer to "what changed" runs everything.
base=$(git -C "$root" merge-base "$sha" origin/main 2>/dev/null || true)
[[ $base != $sha ]] || base=$(git -C "$root" rev-parse --verify -q "$sha^" || true)
changed=()
if (( all )); then everything "--all"
elif [[ -z $base ]]; then everything "nothing to compare $short with"
else
  changed=(${(f)"$(git -C "$root" diff --no-renames --name-only "$base" "$sha")"})
  select_tests "${changed[@]}"
  git -C "$root" diff --quiet "$sha" -- scripts/ci_local.sh || everything "this script is not $short's own"
fi

# --- running steps ----------------------------------------------------------------------------

cache=${KILN_CI_LOGS:-$HOME/.cache/kiln-ci}
logs=$cache/$short
# One checkout, reset to the commit each run: numba keys its caches on a file's path and time, so
# a new one would compile everything again. Not in a hidden folder: Quarto renders nothing there.
work=${KILN_CI_CHECKOUT:-$HOME/Library/Caches/kiln-ci/checkout}
lock=$work.lock
chain_pids=() run_tmp="" in_chain=0 step_pid=""

emit() {  # text: whole, so the lines of chains side by side never mix
  local fd
  if [[ -n $run_tmp ]] && zsystem flock -f fd "$run_tmp/out.lock" 2>/dev/null; then
    print -r -- "$1"; zsystem flock -u $fd
  else print -r -- "$1"; fi
}

post_status() {  # state, description
  (( post && ! plan )) || return 0
  local repo; repo=$(cd "$root" && gh repo view --json nameWithOwner -q .nameWithOwner)
  gh api "repos/$repo/statuses/$sha" -f state="$1" -f context=local-ci -f description="$2" >/dev/null
}

fail() {  # step, text: report the first failure and stop the gate
  mkdir "$run_tmp/failed" 2>/dev/null || exit 1  # another chain failed first
  emit "FAIL  $1${2:+: $2}"
  post_status failure "$1 failed on this Mac" || true
  if (( in_chain )); then kill -USR1 $$; fi  # $$ is the gate itself: it stops the other chains
  exit 1
}

# What passed is remembered in <step>.passed, a hash of the commit and the command. Only steps
# that are a verdict: installs, warm-ups and the build leave something the run needs.
REMEMBERED='(lint|format|types|api-map|collect*|tests*|agents-slow|perf*|gpu*|audio|long)'
passed() { (( ! fresh )) && [[ $(cat "$logs/$1.passed" 2>/dev/null) == "$2" ]]; }

step() {  # [-0] name, command...: run it quietly, logging to $logs/<name>.log. -0: finding no test is a pass
  local none_ok=0; if [[ $1 == -0 ]]; then none_ok=1; shift; fi
  local name=$1; shift
  if (( plan )); then print "run   $name"; return 0; fi
  [[ ! -e $run_tmp/stopping ]] || exit 143
  local log=$logs/$name.log start=$SECONDS rc=0 key
  key=$(print -rl -- "$sha" "$@" | shasum)
  if [[ $name == ${~REMEMBERED} ]] && passed "$name" "$key"; then
    emit "ok    $name (passed earlier on this commit)"; return 0
  fi
  # A process group of its own (perl's setpgrp, then exec), so stopping the gate kills all of it;
  # in the background, so a signal reaches this shell while it waits.
  perl -e 'setpgrp(0, 0); exec @ARGV' -- "$@" >"$log" 2>&1 </dev/null &
  step_pid=$!
  : >"$run_tmp/pg.$step_pid"
  wait $step_pid || rc=$?
  rm -f "$run_tmp/pg.$step_pid"; step_pid=""
  [[ ! -e $run_tmp/stopping ]] || exit 143
  if (( rc && ! (none_ok && rc == 5) )); then  # 5: pytest found no test
    fail "$name ($(( SECONDS - start )) s)" "see $log
$(grep -E '^(FAILED|ERROR) ' "$log" | head -n 20 || true)
$(tail -n 25 "$log" | sed 's/^/      /')"
  fi
  [[ $name != ${~REMEMBERED} ]] || print -r -- "$key" >"$logs/$name.passed"
  emit "ok    $name ($(( SECONDS - start )) s)"
  local slow_tests; slow_tests=$(sed -n 's/^SLOW-REPORT WARN /WARN  slow test: /p' "$log")
  [[ -z $slow_tests ]] || emit "$slow_tests"
}

stop_steps() {  # the EXIT trap: kill every chain and step still running
  : >"$run_tmp/stopping"
  local f pid i sig=TERM
  local -a live
  for pid in $chain_pids; do kill -TERM $pid 2>/dev/null || true; done
  for i in {1..8}; do
    live=()
    for f in $run_tmp/pg.*(N); do if kill -0 -- -${f:e} 2>/dev/null; then live+=${f:e}; fi; done
    (( ${#live} )) || break
    (( i < 4 )) || sig=KILL
    for pid in $live; do kill -$sig -- -$pid 2>/dev/null || true; done
    sleep 0.25
  done
}
chain_term() { if [[ -n $step_pid ]]; then kill -TERM -- -$step_pid 2>/dev/null || true; fi; exit 143; }

chain() {  # function: its steps, side by side with the other chains
  if (( plan )); then ( "$1" ); return 0; fi
  ( in_chain=1; trap - EXIT USR1; trap chain_term TERM INT HUP; "$1" ) &
  chain_pids+=$!
}
ready() { (( plan )) || : >"$run_tmp/$1.done"; }
await() { until (( plan )) || [[ -e $run_tmp/$1.done || -e $run_tmp/stopping ]]; do sleep 0.2; done; }

# --- the steps --------------------------------------------------------------------------------

use_env() {  # name, python: that uv environment and numba cache
  export UV_PYTHON=$2 UV_PROJECT_ENVIRONMENT=$work/.venv-$1 NUMBA_CACHE_DIR=$cache/numba-$1
}
run=(uv run --no-sync)
pytest=($run pytest -q)
windowless="not gpu and not audio and not slow and not perf"

warm() {  # python: compile Kiln's kernels once, not once in every test worker
  step warm-$1 env KILN_AUDIO=offline $run python -c "import kiln; kiln.Synth()
from kiln.sound import _engine, offline; offline.render(0.05)
from kiln.graphics import _tessellate_kernels; _tessellate_kernels.warm_up()"
  step warm-agents-$1 env KILN_AUDIO=offline $run python scripts/warm_agents.py
}

chain_checks() {
  use_env 3.13 3.13
  await installed
  step lint $run ruff check src tests scripts examples
  step format $run ruff format --check src tests scripts examples
  step types $run pyright src
  step api-map $run python scripts/check_api_map.py
}

chain_tests() {
  use_env 3.13 3.13
  export KILN_TYPECHECK=1
  step install-3.13 uv sync --locked --all-extras --group docs
  ready installed
  warm 3.13
  await reference  # quartodoc writes files the tests read
  # The gallery's tests read the rendered site: the docs chain runs them.
  step tests-3.13 $pytest -m "$windowless" -n $workers --dist loadfile --ignore=tests/test_docs_gallery.py
  if (( agents )); then
    step agents-slow $pytest -m agents_slow -n $workers --dist loadfile tests/test_agents_class*.py
  fi
}

chain_311() {  # unchecked, as sketches run; GitHub runs these tests, so here they are only collected
  use_env 3.11 3.11
  export KILN_TYPECHECK=0
  step install-3.11 uv sync --locked --all-extras
  step collect-3.11 $pytest --collect-only -m "$windowless"
  if (( all )); then
    warm 3.11
    await reference
    step tests-3.11 $pytest -m "$windowless" -n $(( (workers + 1) / 2 )) --dist loadfile \
      --ignore=tests/test_docs_gallery.py
  fi
}

chain_docs() {
  use_env docs 3.11
  if (( ! plan )) && passed docs $sha; then
    emit "ok    docs (passed earlier on this commit)"; ready reference; return 0
  fi
  step docs-install uv sync --locked --extra sound --extra video --group docs
  step docs-reference zsh -c 'cd docs && rm -f reference/*.qmd(N) && uv run --no-sync quartodoc build'
  ready reference
  step docs-render zsh -c 'cd docs && KILN_BACKGROUND=1 KILN_CAMERA=none uv run --no-sync quarto render
    for d in media tutorials/media assets; do mkdir -p _site/$d; cp -R $d/. _site/$d/; done'
  if (( ! plan )); then
    local q; local -a missing=()
    for q in ${(f)"$(git ls-files 'docs/*.qmd' | grep -v '/_')"}; do
      [[ -f docs/_site/${${q#docs/}%.qmd}.html ]] || missing+=$q
    done
    (( ! ${#missing} )) || fail docs-site "the render has no HTML for ${missing[*]}"
    local stale; stale=$(git status --porcelain -- docs/_freeze docs/objects.json)
    [[ -z $stale ]] || fail docs-freeze "stale; render these pages in your checkout and commit:
$stale"
  fi
  step docs-gallery $pytest tests/test_docs_gallery.py
  (( plan )) || print -r -- $sha >"$logs/docs.passed"
}

group() {  # name, 1 if the whole group runs, pytest arguments...: the group, the picked files, or nothing
  local name=$1 whole=$2; shift 2
  if (( whole )); then step $name "$@"
  elif (( ${#picked} )); then step -0 $name "$@" "${picked[@]}"
  else emit "skip  $name (nothing it tests changed)"; fi
}

if (( plan )); then
  print "plan for $short (${#changed} changed paths)"
else
  mkdir -p "$logs" "${work:h}"
  if ! mkdir "$lock" 2>/dev/null; then
    holder=$(cat "$lock/pid" 2>/dev/null || true)
    if [[ -z $holder ]] || kill -0 "$holder" 2>/dev/null; then
      print -u2 "another local CI run holds $lock (if none is running, remove it)"; exit 1
    fi
    print "note  removing the stale lock $lock (process $holder is gone)"
  fi
  print -r -- $$ >"$lock/pid"
  run_tmp=$(mktemp -d "${TMPDIR:-/tmp}/kiln-ci-run.XXXXXX")
  : >"$run_tmp/out.lock"
  # zsh skips the EXIT trap when a signal kills it: route them through exit.
  trap 'stop_steps; rm -rf "$lock" "$run_tmp"' EXIT
  trap 'exit 143' TERM; trap 'exit 130' INT; trap 'exit 129' HUP; trap 'exit 1' USR1
  print "local CI for $short in $work (logs: $logs)"
  if [[ $rev == HEAD && -n $(git -C "$root" status --porcelain) ]]; then
    print "note  uncommitted changes in $root are not tested"
  fi
  if git -C "$work" rev-parse --git-dir >/dev/null 2>&1; then
    git -C "$work" checkout --detach --force --quiet "$sha"
    git -C "$work" clean -ffdxq -e '/.venv-*'
  else
    rm -rf "$work"
    git -C "$root" worktree prune
    git -C "$root" worktree add --detach --quiet "$work" "$sha"
  fi
  cd "$work"
  export PYTEST_ADDOPTS="-p no:cacheprovider ${PYTEST_ADDOPTS:-}"  # chains share the checkout
  export KILN_SLOW_REPORT=1  # tests/_slow_report.py names each unmarked test over a second
fi

if (( ! timing )); then
  [[ -z $why ]] || print "note  every window, audio and slow agent test runs: $why"
  chain chain_checks
  chain chain_tests
  chain chain_311
  chain chain_docs
  for pid in $chain_pids; do wait $pid || fail "a chain of steps" "ended with status $?; logs: $logs"; done
  chain_pids=()
fi

export KILN_BACKGROUND=1 KILN_TEST_TAILS=1
use_env 3.13 3.13
slow="(gpu or slow) and not audio and not agents_slow"
if (( timing )); then step install-3.13 uv sync --locked --all-extras --group docs
else
  step build uv build --wheel --out-dir "$work/dist"
  group gpu $gpu $pytest -m "$slow and not gpu_timing" -n $gpu_workers --dist loadfile --durations=40
  group audio $audio $pytest -m audio --durations=15
  (( agents )) || group agents-slow 0 $pytest -m agents_slow -n $workers --dist loadfile
fi
if (( timing || all )); then  # one at a time, with nothing else running
  step perf env KILN_TYPECHECK=1 $pytest -m "not gpu and not audio and not slow and perf"
  step gpu-timing $pytest -m "$slow and gpu_timing" --durations=40
fi
if (( all )); then step long $pytest -m long --durations=10; fi

if (( plan )); then exit 0; fi
what="the tests this change needs"
[[ -z $why ]] || what="every test but the speed checks"
(( ! all )) || what="every test"
(( ! timing )) || what="speed checks only"
post_status success "passed on this Mac ($what) in $SECONDS s"
print "LOCAL CI PASSED $sha in $SECONDS s ($what)"
