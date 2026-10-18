#!/bin/zsh
# Runs Kiln's CI on this Mac, on the exact commit, in a clean checkout.
#
# GitHub Actions stopped running when the repo went private (2026-10-16: the free plan's
# minutes ran out), so this is the merge gate instead. It repeats what the three workflows
# check, step for step:
#   ci.yml              ruff, pyright, the GL-free tests (type-checked on 3.13; on 3.11 all
#                       collected, the `kiln_messages` ones run unchecked), the API map, the
#                       Python version and the build, on Python 3.11 and 3.13
#   ci-agents-slow.yml  the slow agent-class tests, on Python 3.13
#   docs.yml            the API reference, every page rendered from its frozen output, the
#                       gallery tests
# What CI adds over a run in your own checkout is a clean one: the commit is checked out
# into a throwaway worktree, so an untracked or uncommitted file can't make it pass, and
# every environment is installed from uv.lock (`uv sync --locked`), which also fails when the
# lock is out of date. A docs page whose .qmd changed without a local re-render is re-run by
# Quarto; GitHub's runners can't open a window, so CI failed there. This Mac can, so instead
# a render that changes any _freeze file fails the docs step.
#
#   scripts/ci_local.sh                  # check HEAD
#   scripts/ci_local.sh 1a2b3c4          # check another commit
#   scripts/ci_local.sh --full           # also the gpu, audio and slow tests: the one
#                                        # full-suite run a PR needs (KILN_BACKGROUND=1)
#   scripts/ci_local.sh --all            # the slow agent-class tests even if no agent code changed
#   scripts/ci_local.sh --post           # and record the result on GitHub as the `local-ci`
#                                        # status of the commit, which `gh pr checks` shows
#   scripts/ci_local.sh --skip-docs      # leave out the docs step
#   scripts/ci_local.sh --docs-only      # only the docs step
#
# It prints one line per step and `LOCAL CI PASSED <sha>` at the end, and exits nonzero on
# the first failure, naming the step and its log. Logs stay in $KILN_CI_LOGS (default
# ~/.cache/kiln-ci/<sha>), the throwaway worktree is removed on exit.
set -euo pipefail

self=$0
root=${0:A:h:h}
full=0
post=0
docs=1
tests=1
all=0
workers=${KILN_CI_WORKERS:-6}
rev=HEAD

usage() {
  print -u2 "usage: $self [--full] [--all] [--post] [--skip-docs | --docs-only] [COMMIT]"
  exit 2
}

while (( $# )); do
  case $1 in
    --full) full=1 ;;
    --post) post=1 ;;
    --skip-docs) docs=0 ;;
    --docs-only) tests=0 ;;
    --all) all=1 ;;
    -h|--help) usage ;;
    -*) usage ;;
    *) rev=$1 ;;
  esac
  shift
done

sha=$(git -C "$root" rev-parse --verify "$rev^{commit}")
short=${sha[1,7]}
logs=${KILN_CI_LOGS:-$HOME/.cache/kiln-ci}/$short
mkdir -p "$logs"
work=$(mktemp -d "${TMPDIR:-/tmp}/kiln-ci-$short.XXXXXX")

cleanup() {
  git -C "$root" worktree remove --force "$work" 2>/dev/null || rm -rf "$work"
}
trap cleanup EXIT

if [[ -n $(git -C "$root" status --porcelain) && $rev == HEAD ]]; then
  print "note: uncommitted changes in $root are not tested; only commit $short is"
fi

post_status() {  # state, description
  (( post )) || return 0
  local repo
  repo=$(cd "$root" && gh repo view --json nameWithOwner -q .nameWithOwner)
  gh api "repos/$repo/statuses/$sha" -f state="$1" -f context=local-ci -f description="$2" >/dev/null
}

step() {  # name, command...: runs one step, quietly, logging to $logs/<name>.log
  local name=$1; shift
  local log="$logs/$name.log"
  local start=$SECONDS
  if "$@" >"$log" 2>&1; then
    print "ok    $name ($(( SECONDS - start )) s)"
  else
    print "FAIL  $name ($(( SECONDS - start )) s): see $log"
    tail -n 25 "$log" | sed 's/^/      /'
    post_status failure "$name failed on this Mac"
    exit 1
  fi
}

print "local CI for $short in $work (logs: $logs)"
git -C "$root" worktree add --detach --quiet "$work" "$sha"
cd "$work"

# ci.yml. One environment per Python, side by side, so neither re-syncs the other. 3.13 runs
# the GL-free tests type-checked, in $workers processes, a file to each (so tests that share a
# module's state stay together). 3.11 runs them unchecked, which is how sketches run and the
# only way Kiln's own messages for a wrong type are reached; but only the tests marked
# `kiln_messages` mean something there, so 3.11 collects the whole selection (every test file
# imports and parametrizes on 3.11) and runs just those. The `perf` timing guards run alone
# after, on both.
ci="not gpu and not audio and not slow"
if (( tests )); then
  for py in 3.13 3.11; do
    # Numba's caches outlive the throwaway worktree, one per Python: a cold cache costs every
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
    if [[ $py == 3.13 ]]; then
      step "tests-${mode[1]}-$py" "${(@)mode[2,-1]}" uv run --no-sync pytest -q \
        -m "$ci and not perf" -n "$workers" --dist loadfile
    else
      step "collect-$py" "${(@)mode[2,-1]}" uv run --no-sync pytest -q --collect-only \
        -m "$ci and not perf"
      step "tests-${mode[1]}-$py" "${(@)mode[2,-1]}" uv run --no-sync pytest -q \
        -m "$ci and not perf and kiln_messages" -n "$workers" --dist loadfile
    fi
    step "perf-$py" "${(@)mode[2,-1]}" uv run --no-sync pytest -q -m "$ci and perf"
  done
  step build uv build --wheel --out-dir "$work/dist"
  # ci-agents-slow.yml ran these nightly and when the agents changed; here, when the commit
  # changes them against main (or with --all). --full runs them with the rest of the slow tests.
  base=$(git merge-base "$sha" origin/main 2>/dev/null || print "$sha")
  if (( all )) || git diff --name-only "$base" "$sha" | grep -qE '^(src/kiln/agents/|tests/test_agents_class|pyproject.toml|uv.lock)'; then
    # On 3.13, as ci-agents-slow.yml ran them (the loop above ends on 3.11).
    (( full )) || step agents-slow env UV_PYTHON=3.13 UV_PROJECT_ENVIRONMENT="$work/.venv-3.13" \
      NUMBA_CACHE_DIR="${KILN_CI_LOGS:-$HOME/.cache/kiln-ci}/numba-3.13" \
      uv run --no-sync pytest -q -m "slow and not gpu and not audio" -n "$workers" \
      --dist loadfile tests/test_agents_class*.py
  else
    print "skip  agents-slow (no agent changes against main; --all runs it)"
  fi
fi

# docs.yml: the reference, then every page from its frozen output. A page Quarto had to run
# again rewrites its _freeze, which CI's runners couldn't have done: that fails here.
if (( docs )); then
  export UV_PYTHON=3.11 UV_PROJECT_ENVIRONMENT="$work/.venv-docs"
  step docs-install uv sync --locked --extra sound --group docs
  step docs-reference zsh -c 'cd docs && rm -f reference/*.qmd(N) && uv run --no-sync quartodoc build'
  step docs-render zsh -c 'cd docs && KILN_BACKGROUND=1 uv run --no-sync quarto render'
  stale=$(git status --porcelain -- docs/_freeze docs/objects.json)
  if [[ -n $stale ]]; then
    print "FAIL  docs-freeze: these generated files are stale (pages Quarto re-ran, or the"
    print "      API index quartodoc rewrote); re-render in your checkout and commit them:"
    print -- "$stale" | sed 's/^/      /'
    post_status failure "stale docs _freeze"
    exit 1
  fi
  print "ok    docs-freeze (every page rendered from its frozen output)"
  step docs-media zsh -c 'cd docs && for d in media tutorials/media assets; do
      mkdir -p "_site/$d" && cp -R "$d/." "_site/$d/"; done'
  step docs-gallery uv run --no-sync pytest -q tests/test_docs_gallery.py
fi

# What GitHub's runners can't do: windows, the audio device, the slow tests. This is the one
# full-suite run a PR needs: with the steps above it covers every test, and the GL-free ones
# don't run again. Serial: these open windows and measure time.
if (( full )); then
  export UV_PYTHON=3.13 UV_PROJECT_ENVIRONMENT="$work/.venv-full" \
    NUMBA_CACHE_DIR="${KILN_CI_LOGS:-$HOME/.cache/kiln-ci}/numba-3.13"
  step full-install uv sync --locked --all-extras --group docs
  step full-gpu-slow env KILN_BACKGROUND=1 uv run --no-sync pytest -q -m "(gpu or slow) and not audio" --durations=40
  step full-audio env KILN_BACKGROUND=1 uv run --no-sync pytest -q -m audio --durations=15
fi

summary="passed on this Mac"
(( full )) && summary+=" (full suite)"
post_status success "$summary"
print "LOCAL CI PASSED $sha"
