#!/bin/zsh
# Runs Kiln's CI on this Mac, on the exact commit, in a clean checkout.
#
# GitHub Actions stopped running when the repo went private (2026-10-16: the free plan's
# minutes ran out), so this is the merge gate instead. It repeats what the three workflows
# check, step for step:
#   ci.yml              ruff, pyright, the GL-free tests (type-checked on 3.13; on 3.11 all
#                       collected; --full also runs them there unchecked, the `kiln_messages`
#                       ones and the rest), the API map, the Python version and the build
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
# What `LOCAL CI PASSED` means: the default tier's checks ran, and the line says which tier
# (`(direct tier)`, `(full suite)`); it does not mean every check that could reach the change ran.
# Three tiers, by how much of the suite a run covers:
#   (no flag)  the direct tier, the per-PR merge gate: lint, format, types, the API map, the build,
#              every windowless test on Python 3.13 (whole, not scoped) and an import-and-collect
#              check on 3.11 (no 3.11 test run); and from the scope table only the gpu, gpu-timing,
#              perf, audio and slow agent-class tests that DIRECTLY test a changed module (the test
#              file itself uses it), plus the one runs-and-exits test of each example the change
#              reaches; the docs chain only when a docs file changed (a src/kiln change builds the
#              API reference alone). The quick non-GPU gate that used to be the default is gone: this
#              one includes the direct window tests, so a renderer change takes minutes.
#              The default tier is RAISED to the affected tier with nothing narrowed whenever the
#              table cannot narrow the change: a core module (kiln/__init__, app, _state, _window,
#              color, utils: whatever the table finds used by five or more units), the gate files,
#              conftest, pyproject, the lock, an unknown or empty diff, a file the table cannot
#              read, a failure of its own. One `note` line says that and why (--plan shows it).
#              What only an explicit --full adds: the timing steps, and the 3.11 run of the tests
#              that need no window (GitHub's `test (3.11)` job runs that same selection).
#              A change of comments and docstrings alone is not a change to the code: it builds the
#              API reference and selects no window, audio or timing test, core module or not.
#   --timing   the speed checks and nothing else, alone on the machine: the `perf` guards and the
#              `gpu_timing` tests that directly test the change (with --all: every one). They
#              measure wall-clock time, so a busy Mac fails them: run this when it is quiet.
#   --full     the affected tier: every test a change can reach through the import graph (the
#              behavioural example, notebook and docs tests, the 3.11 test run, the docs chain).
#   --all      everything, whatever changed.
#   --docs-only  (default tier) the docs chain alone: no lint, no test, no window or audio step.
#
# Scoped by change: what the changed paths (against origin/main) cannot reach does not run. One
# table, scripts/ci_scope.py (see "Scoped steps" and "The direct tier" in its docstring; --tier
# direct for the default, affected for --full), decides the gpu/slow tests (all, a list of test
# files and node ids, or none), the gpu_heavy ones, the audio tests, the slow agent-class tests, the
# docs, and in the direct tier the perf tests; lint, types, the windowless tests, the API map and the
# build always run. The gate
# asks it once, below, and runs the copy of ci_scope.py beside this script, in the checkout the
# script was started from; the commit's tree, read from git, is the table's facts. That copy is only
# the commit's own when nothing is edited: so a change to the files that define the gate (this
# script, ci_scope.py, tests/conftest.py and tests/_*.py, pyproject.toml, uv.lock) runs everything
# here, before the table is asked, and so does a gate whose scripts/ci_scope.py or scripts/ci_local.sh
# differ from the commit's (uncommitted edits, or another commit checked out): a `note` line says so.
# Anything else short of a clear answer (a failure, output it can't parse, a file the table's
# Python cannot read, an unknown diff, a core module, --all) runs everything too, with a `note`
# line saying why: in the default tier the run is raised (see above).
#
# The windowless steps run side by side, in chains, then the timing steps alone:
#   lint-types  install 3.13, then ruff, format, pyright, the API map
#   tests-3.13  warm-ups, the type-checked GL-free tests (--full: and the slow agent-class tests)
#   tests-3.11  install, collect; then the window environment's install (direct tier); --full:
#               warm-ups, collect, the `kiln_messages` tests, the rest unchecked (not when raised)
#   agents-slow (direct tier) the slow agent-class tests when due, once the warm-ups are done
#   docs        install, API reference, render, site and _freeze checks, media, gallery tests
#               (direct tier, src/kiln changed, no docs file: install, API reference, its index only)
#   alone       direct: build, then the audio step, then the gpu pixel step
#               --full: perf-3.13, perf-3.11, build (the perf guards measure time), then --full's steps
# --full's gpu and slow tests are two steps: full-gpu-pixel (the tests that only compare pixels or
# values, on KILN_CI_GPU_WORKERS workers, default 3, --dist loadfile: one hidden window each), then
# full-gpu-timing (the `gpu_timing` tests, which measure time: alone); full-audio follows, alone.
# What they share, and why they don't collide: each chain has its own uv environment, and its
# own numba cache; the two 3.13 chains start once lint-types has installed that environment; the
# test steps that read docs/objects.json and docs/_sidebar.yml (quartodoc rewrites them) start
# once docs-reference has finished; the docs steps are the only writers of docs/_site,
# docs/reference, docs/.quarto and docs/_freeze, and the freeze check looks at git state only
# there; pytest's own cache is off (PYTEST_ADDOPTS) because several pytest runs share the
# checkout. pytest workers: KILN_CI_WORKERS (default 6) on 3.13, half of that on 3.11, so the
# chains stay near the machine's cores. Each step runs in its own process group: the first step
# to fail names itself and its log, and every other chain is stopped and its processes killed.
#
# The test steps print a `WARN  slow test:` line for each test that isn't marked `slow` and took
# over a second, unless tests/over_one_second.py allows it. It never fails the gate.
#
# A step that passed on a commit is not run again on that commit: its line says `passed earlier on
# this commit`. So a run that failed late, or one that adds --full, picks up where the last one
# stopped. The memory is a <step>.passed file beside the step's log, holding a hash of the commit and
# the step's command (the worker count aside): another commit, or another list of tests, runs it.
# Installs, warm-ups and the build always run. --fresh runs everything.
#
#   scripts/ci_local.sh                  # check HEAD, in the direct tier (see above)
#   scripts/ci_local.sh 1a2b3c4          # check another commit
#   scripts/ci_local.sh --full           # the affected tier: also the gpu, audio and slow tests the
#                                        # change can reach (KILN_BACKGROUND=1). The
#                                        # costly `gpu_heavy` tests run only when the scope table
#                                        # finds one that uses a changed path; otherwise the
#                                        # gpu smoke set (gpu and not gpu_heavy) stands in. The
#                                        # slow agent-class tests (`agents_slow`) likewise run, as
#                                        # their own parallel step, only when the table selects them
#   scripts/ci_local.sh --all            # --full, and the slow agent-class tests and the gpu_heavy
#                                        # tests even if no agent or graphics code changed, and the
#                                        # long forms (`-m long`) of the tests the other steps run
#                                        # in a short form
#   scripts/ci_local.sh --post           # and record the result on GitHub as the `local-ci`
#                                        # status of the commit, which `gh pr checks` shows
#   scripts/ci_local.sh --skip-docs      # leave out the docs step
#   scripts/ci_local.sh --docs-only      # only the docs step
#   scripts/ci_local.sh --timing         # only the speed checks (see above)
#   scripts/ci_local.sh --fresh          # run again what already passed on this commit
#   scripts/ci_local.sh --plan [...]     # what the same arguments would run, then exit: one line per
#                                        # step, `run   <step>` or `skip  <step> (<reason>)`, in order,
#                                        # with a file count where a step runs on a list of test files,
#                                        # under a `chain <name>:` line for each side-by-side chain.
#                                        # Reads git only (the commit, its merge base with origin/main,
#                                        # the changed paths): no lock, no checkout, no install, no
#                                        # test, so it is safe while another run holds the checkout
#
# It prints one line per step (as the step ends; lines of different chains never mix) and `LOCAL CI PASSED <sha> in <N> s (<tier>)` at the end (N: the run's wall
# time in seconds), and exits nonzero on the first failure, naming the step and its log. Logs
# stay in $KILN_CI_LOGS (default ~/.cache/kiln-ci/<sha>); the checkout stays at
# ~/Library/Caches/kiln-ci/checkout for the next run.
set -euo pipefail
zmodload zsh/system  # zsystem flock: one chain prints at a time
setopt NO_BG_NICE    # zsh runs background jobs at nice +5 (and a job in a job at +10): the steps are all background jobs, and must not yield to every other process on the Mac

self=$0
root=${0:A:h:h}
full=0
post=0
docs=1
tests=1
all=0
plan=0
fresh=0
timing_only=0
workers=${KILN_CI_WORKERS:-6}
rev=HEAD

usage() {
  print -u2 "usage: $self [--full] [--all] [--post] [--plan] [--fresh] [--skip-docs | --docs-only | --timing] [COMMIT]"
  exit 2
}

while (( $# )); do
  case $1 in
    --full) full=1 ;;
    --post) post=1 ;;
    --skip-docs) docs=0 ;;
    --docs-only) tests=0 ;;
    --all) all=1 ;;
    --timing) timing_only=1 ;;
    --fresh) fresh=1 ;;
    --plan) plan=1 ;;
    -h|--help) usage ;;
    -*) usage ;;
    *) rev=$1 ;;
  esac
  shift
done

if (( timing_only )); then
  if (( full || ! docs || ! tests )); then usage; fi
  tests=0; docs=0  # the timing steps are all that runs
elif (( all )); then full=1; fi  # --all is --full with no path rule narrowing it
timing=$(( full || timing_only ))  # the steps that measure wall-clock time: only when asked for
whole_311=$full  # the windowless tests again on 3.11: only when asked for (GitHub runs them there)
# The tiers: the default gate runs what directly tests the change (the direct tier), --full what
# the change can affect (the affected tier, as before), --all everything.
tier=direct; (( full )) && tier=affected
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
if (( all )); then unscoped="--all"; fi
if base=$(git -C "$root" merge-base "$sha" origin/main 2>/dev/null); then
  if [[ $base == $sha ]]; then
    base=$(git -C "$root" rev-parse --verify -q "$sha^") || {
      base=$sha; unscoped=${unscoped:-"a root commit: nothing to compare it with"}; }
  fi
else
  base=$sha
  unscoped=${unscoped:-"no merge base with origin/main"}
fi
# --no-renames: a rename changes both names, as ci_scope.py counts it
changed=$(git -C "$root" diff --no-renames --name-only "$base" "$sha" || true)  # a variable, not a pipe

# The files that define the gate and every test's environment select everything here, whatever the
# table's own rules say (a bug in the table must not be able to narrow its own change); and so does
# a gate that is not running the commit's own scripts: the table is then not the one under test.
if [[ -z $unscoped ]]; then
  for p in ${(f)changed}; do
    if [[ $p == (scripts/ci_scope.py|scripts/ci_local.sh|tests/conftest.py|tests/_*|pyproject.toml|uv.lock) ]]; then
      unscoped="$p defines the gate or every test's environment"; break
    fi
  done
fi
if [[ -z $unscoped ]] && ! git -C "$root" diff --quiet "$sha" -- scripts/ci_scope.py scripts/ci_local.sh 2>/dev/null; then
  unscoped="the gate's own files (scripts/ci_scope.py, scripts/ci_local.sh) in $root are not the ones in commit $short"
fi

# What the changed paths select, asked of scripts/ci_scope.py once. The result is in sc_kind (per
# step: all, files, mark or skip), sc_reason and sc_files (a list of test files or node ids, one per
# line). Whatever is short of a clear answer sets `unscoped` (the reason) and every step runs.
scope_steps=(full-gpu-slow gpu-heavy full-audio agents-slow docs)
[[ $tier == direct ]] && scope_steps+=(perf)  # the direct tier also scopes the timing guards
typeset -A sc_kind sc_reason sc_files
text_only=""  # source files whose code did not change (comments, docstrings): no test is selected by them
exports_only=""  # core files whose change only added exports (imports, __all__ names): scoped as ordinary
scope_all() {  # reason: every scoped step runs unscoped
  local step
  unscoped=$1
  for step in $scope_steps; do sc_kind[$step]=all; sc_reason[$step]=$1; sc_files[$step]=""; done
}
read_scope() {
  local py=/usr/bin/python3 tree basetree out why="" line step nl=$'\n' p
  local -a w lines basearg
  [[ -z $unscoped ]] || { scope_all "$unscoped"; return 0; }
  [[ -x $py ]] || py=python3  # stdlib only: it runs before any environment exists
  tree=$(mktemp -d "${TMPDIR:-/tmp}/kiln-ci-scope.XXXXXX") || { scope_all "scoping failed: no temporary directory"; return 0; }
  # The facts are the commit's own files, read from git (a checkout may not exist yet, and --plan makes none).
  if ! git -C "$root" archive "$sha" -- ':(glob)src/**/*.py' ':(glob)tests/**/*.py' \
      ':(glob)examples/**/*.py' bench scripts ':(glob)docs/**/*.qmd' ':(glob)docs/**/*.py' | tar -x -C "$tree"; then
    why="git archive of $short failed"
  elif [[ ! -f $root/scripts/ci_scope.py ]]; then
    why="$root/scripts/ci_scope.py is missing"
  else
    # The base commit's copies of the changed source files: a core file that only gained exports
    # (imports, __all__ names) is then an ordinary change (ci_scope.py exports_only; any doubt: core).
    basetree=$(mktemp -d "${TMPDIR:-/tmp}/kiln-ci-base.XXXXXX") || basetree=""
    if [[ -n $basetree ]]; then
      for p in ${(f)changed}; do
        if [[ $p == src/kiln/*.py ]] && git -C "$root" cat-file -e "$base:$p" 2>/dev/null; then
          git -C "$root" archive "$base" -- "$p" | tar -x -C "$basetree" || true
        fi
      done
    fi
    # An array, because zsh keeps ${basetree:+--base-tree "$basetree"} as one word and ci_scope.py rejects it.
    [[ -z $basetree ]] || basearg=(--base-tree "$basetree")
    if ! out=$("$py" "$root/scripts/ci_scope.py" --paths-from - --tier "$tier" --repo "$tree" $basearg <<<"$changed"); then
      why="ci_scope.py exited nonzero"
    fi
  fi
  rm -rf "$tree" ${basetree:-}
  if [[ -z $why ]]; then
    lines=("${(@f)out}")
    [[ ${lines[1]-} == "all yes "* || ${lines[1]-} == "all no "* ]] || why="ci_scope.py printed no answer I can read"
    for line in $lines[2,-1]; do
      [[ -z $why ]] || break
      w=(${=line})
      case ${w[1]-} in
        group) if [[ ${w[2]-} == exports-only && -n ${w[3]-} ]]; then exports_only+=" ${w[3]}"; fi
          if [[ ${w[2]-} == text-only && -n ${w[3]-} ]]; then text_only+=" ${w[3]}"; fi ;;
        run)
          step=${w[2]-}
          if (( ${scope_steps[(Ie)$step]} )) && [[ ${w[3]-} == (all|files|mark|reference) ]]; then
            sc_kind[$step]=${w[3]}; sc_reason[$step]=${w[4,-1]}; sc_files[$step]=""
          else why="unreadable line: $line"; fi ;;
        skip)
          step=${w[2]-}
          if (( ${scope_steps[(Ie)$step]} )); then sc_kind[$step]=skip; sc_reason[$step]=${w[3,-1]}; sc_files[$step]=""
          else why="unreadable line: $line"; fi ;;
        file)
          step=${w[2]-}
          if (( ${scope_steps[(Ie)$step]} )) && [[ -n ${w[3]-} ]]; then sc_files[$step]+="${sc_files[$step]:+$nl}${w[3]}"
          else why="unreadable line: $line"; fi ;;
        *) why="unreadable line: $line" ;;
      esac
    done
  fi
  if [[ -z $why ]]; then  # every step decided, a file list exactly where the step runs on files
    for step in $scope_steps; do
      case ${sc_kind[$step]-} in
        files) [[ -n ${sc_files[$step]} ]] || why="$step runs on files and names none" ;;
        mark) [[ $step == gpu-heavy && -z ${sc_files[$step]} ]] || why="unexpected mark step $step" ;;
        reference) [[ $step == docs && -z ${sc_files[$step]} ]] || why="unexpected reference step $step" ;;
        all|skip) [[ -z ${sc_files[$step]} ]] || why="$step has files but is not a file step" ;;
        *) why="no decision for $step" ;;
      esac
    done
  fi
  if [[ -n $why ]]; then scope_all "scoping failed ($why)"; return 0; fi
  if [[ ${lines[1]} == "all yes "* ]]; then scope_all "${lines[1]#all yes }"; fi
}
read_scope
# "Everything" in the default tier means the affected tier, unscoped: whenever the table could not narrow a
# change (the gate files, conftest, pyproject, the lock, an unknown or empty diff, a file it cannot
# read, a failure of its own, a core module: all of them `unscoped`), the default tier is raised to
# the affected tier with every step unscoped, but for the steps only an explicit --full runs (the
# timing steps, the whole 3.11 run). One place, one note line. (--docs-only and --timing raise nothing.)
raised=""
if [[ $tier == direct && -n $unscoped ]] && (( tests )); then
  raised=$unscoped
  full=1; tier=affected
  scope_steps=(${scope_steps:#perf})
  unset 'sc_kind[perf]' 'sc_reason[perf]' 'sc_files[perf]'
  scope_all "$unscoped"
fi
unscoped_note() {  # the one note line for a run that checks everything
  if [[ -n $raised ]]; then print "note  $raised: the default tier is raised: everything runs but the timing steps and the whole 3.11 run (--full)"
  elif [[ -n $unscoped ]]; then print "note  $unscoped: everything runs"; fi
  [[ -z $exports_only ]] || print "note  only exports added to a core file ($exports_only ): scoped as an ordinary change, not core"
  [[ -z $text_only ]] || print "note  only comments, docstrings or layout changed ($text_only ): the API reference is built, no test selected"
}
# The slow agent-class tests (ci-agents-slow.yml ran them nightly and when the agents changed).
agents_slow=0; [[ ${sc_kind[agents-slow]} == skip ]] || agents_slow=1
# The gpu_heavy tests (every-example renders, doc still frames, texture churn) cost most of the gpu minutes.
gpu_heavy=0; [[ ${sc_kind[gpu-heavy]} == skip ]] || gpu_heavy=1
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

chain_pids=() chain_names=()
in_chain=0
run_tmp=""

emit() {  # text: print it whole, so the lines of chains running side by side never mix
  local fd
  if [[ -n $run_tmp ]] && zsystem flock -f fd "$run_tmp/out.lock" 2>/dev/null; then
    print -r -- "$1"
    zsystem flock -u $fd
  else
    print -r -- "$1"
  fi
}

skip() {  # name, reason: a step this commit leaves out; the run says so as --plan does
  emit "skip  $1 ($2)"
}

left_out() {  # name, reason: a step the flags leave out; only --plan lists these
  (( plan )) && skip "$@"
  return 0
}

announced=" "
scoped() {  # name: 0 if the scope table has this step run (a run line says how many files), else the skip line and 1
  local name=$1 n
  case ${sc_kind[$name]} in
    skip) skip "$name" "${sc_reason[$name]}"; return 1 ;;
    files) n=$(print -r -- "${sc_files[$name]}" | grep -c .)
      emit "run   $name ($n files: ${sc_reason[$name]})"; announced+="$name " ;;
    mark) emit "run   $name (${sc_reason[$name]})" ;;
    reference) emit "run   $name (API reference only: ${sc_reason[$name]})" ;;
    all) if [[ $name == gpu-heavy ]]; then emit "run   $name"; fi ;;
  esac
  return 0
}

gate_fail() {  # text, status description: report the failure that stops the gate, and stop it
  if (( in_chain )); then
    mkdir "$run_tmp/failed" 2>/dev/null || exit 143  # another chain failed first: it speaks
    emit "$1"
    post_status failure "$2" || true
    kill -USR1 $$  # $$ is the gate itself: it stops the other chains and exits 1
    exit 1
  fi
  emit "$1"
  post_status failure "$2" || true
  exit 1
}

run_group() {  # log, command...: the command as a process group of its own, output to the log; its status in grc
  # (perl's setpgrp, then exec: same pid), so a gate that stops kills all of it; a background job
  # so a signal reaches this shell while it waits; stdin /dev/null: a process outside the
  # terminal's group must not read the terminal.
  local log=$1 spid
  shift
  perl -e 'setpgrp(0, 0); exec @ARGV' -- "$@" >"$log" 2>&1 </dev/null &
  spid=$!
  cur_spid=$spid  # a signal that reaches the chain before the line below still finds the step
  : >"$run_tmp/pg.$spid"
  grc=0
  wait $spid || grc=$?
  rm -f "$run_tmp/pg.$spid"
  cur_spid=""
}

# What passed on this commit (see the header): <step>.passed beside the step's log holds this key.
passed_key() {  # command...: the commit and the command, without the number of workers
  local arg skipnext=0
  local -a words=("$sha")
  for arg in "$@"; do
    if (( skipnext )); then skipnext=0; continue; fi
    if [[ $arg == -n ]]; then skipnext=1; else words+=("$arg"); fi
  done
  print -rl -- "${words[@]}" | shasum
}
passed_before() {  # name, command...: 0, and the step's line, when it already passed on this commit
  local name=$1; shift
  (( ! fresh )) && [[ $(cat "$logs/$name.passed" 2>/dev/null) == "$(passed_key "$@")" ]] || return 1
  emit "ok    $name (passed earlier on this commit)"
}
remember() {  # name, command...
  local name=$1; shift
  print -r -- "$(passed_key "$@")" >"$logs/$name.passed"
}
# The steps whose pass is only a verdict. The others leave something the run needs (an environment,
# a warm cache, the wheel, the rendered pages: chain_docs remembers the docs steps as one).
VERDICTS='(lint|format|types|api-map|collect-*|tests-*|agents-slow|perf|perf-*|full-gpu-*|full-audio|full-long)'

step() {  # [-5] name, command...: runs one step, quietly, logging to $logs/<name>.log (--plan: lists it)
  local rc5=0
  if [[ $1 == -5 ]]; then
    # pytest's exit 5 (nothing collected) is a pass, when collecting the same selection again
    # serially (no -n) confirms it is empty: a file list whose tests the mark expression drops.
    # A bad node id or path (exit 4 there) or a selection that does collect fails the step
    rc5=1; shift
  fi
  local name=$1; shift
  if (( plan )); then
    [[ $announced == *" $name "* ]] || emit "run   $name"
    return 0
  fi
  [[ ! -e $run_tmp/stopping ]] || exit 143  # the gate is stopping: start nothing more
  local log="$logs/$name.log" start=$SECONDS ok=1 rc=0 warn failed why="" msg note=""
  if [[ $name == ${~VERDICTS} ]] && passed_before "$name" "$@"; then return 0; fi
  run_group "$log" "$@"
  rc=$grc
  [[ ! -e $run_tmp/stopping ]] || exit 143
  if (( rc != 0 && !(rc5 && rc == 5) )); then ok=0; fi
  if (( ok && rc == 5 )); then
    # Exit 5 is "nothing selected" only when it is: under xdist one wrong node id or missing path
    # empties the whole run with exit 5 too. The same arguments are collected once more, serially
    # (no -n): exit 4 is a selection pytest cannot collect (a bad id or path: the step fails and
    # names it), exit 5 confirms an empty selection, and a collection that finds tests fails.
    local -a probe=()
    local arg skipnext=0 crc
    for arg in "$@"; do
      if (( skipnext )); then skipnext=0; continue; fi
      case $arg in
        -n|--dist) skipnext=1 ;;
        --durations=*|-q) ;;
        *) probe+=$arg ;;
      esac
    done
    run_group "$log.collect" "${probe[@]}" --collect-only -q
    crc=$grc
    [[ ! -e $run_tmp/stopping ]] || exit 143
    case $crc in
      5) ;;
      0) ok=0; why="the run collected no test, but collecting the same selection serially finds: $(tail -n 1 "$log.collect")" ;;
      *) ok=0; why="the selection cannot be collected (pytest exit $crc: a wrong node id or path?)"
         why+=$'\n'"$(grep -E '^ERROR' "$log.collect" | head -n 10 || true)" ;;
    esac
  fi
  # The creep guard (tests/_slow_report.py, on with KILN_SLOW_REPORT): one line per test that
  # isn't marked `slow`, isn't in tests/over_one_second.py, and took over a second. Only a warning.
  if (( ok )); then
    if (( rc )); then note=", nothing selected"; fi
    if [[ $name == ${~VERDICTS} ]]; then remember "$name" "$@"; fi
    msg="ok    $name ($(( SECONDS - start )) s$note)"
    warn=$(grep -h '^SLOW-REPORT WARN ' "$log" | sed 's/^SLOW-REPORT WARN /WARN  slow test: /' || true)
    [[ -z $warn ]] || msg+=$'\n'$warn
    emit "$msg"
  else
    msg="FAIL  $name ($(( SECONDS - start )) s): see $log"
    if (( rc == 5 && !rc5 )); then why="no test was selected, and this step must run at least one"; fi
    [[ -z $why ]] || msg+=$'\n'$why
    failed=$(grep -E '^(FAILED|ERROR) ' "$log" | head -n 20 || true)
    [[ -z $failed ]] || msg+=$'\n'$failed
    msg+=$'\n'"$(tail -n 25 "$log" | sed 's/^/      /')"
    gate_fail "$msg" "$name failed on this Mac"
  fi
}

stop_chains() {  # kill every chain and every step still running (the EXIT trap: a failure, or a signal)
  [[ -n $run_tmp && -d $run_tmp ]] || return 0
  : >"$run_tmp/stopping"
  local f pid i sig=TERM
  local -a live
  for pid in $chain_pids; do kill -TERM $pid 2>/dev/null || true; done
  for i in 1 2 3 4 5 6 7 8; do
    live=()
    for f in $run_tmp/pg.*(N); do
      pid=${f:e}
      if kill -0 -- -$pid 2>/dev/null || kill -0 $pid 2>/dev/null; then live+=$pid; fi
    done
    (( ${#live} )) || break
    for pid in $live; do kill -$sig -- -$pid 2>/dev/null || kill -$sig $pid 2>/dev/null || true; done
    sleep 0.25
    if (( i >= 3 )); then sig=KILL; fi
  done
}

cur_spid=""
chain_term() {  # a signal reached a chain: the step it has started goes with it, then the chain exits
  if [[ -n $cur_spid ]]; then
    kill -TERM -- -$cur_spid 2>/dev/null || kill -TERM $cur_spid 2>/dev/null || true
  fi
  exit 143
}

run_chain() {  # name, function: a chain of steps; run in the background (--plan: here, in order)
  local name=$1; shift
  if (( plan )); then
    print "chain $name: side by side with the other chains"
    ( "$@" )
    return 0
  fi
  ( in_chain=1; trap - EXIT USR1; trap chain_term TERM INT HUP; "$@" ) &
  chain_pids+=($!)
  chain_names+=($name)
}

join_chains() {  # wait for every chain; a chain that fails has told us (USR1: exit 1, see the trap)
  local i rc
  for (( i = 1; i <= ${#chain_pids}; i++ )); do
    rc=0
    wait $chain_pids[i] || rc=$?
    if (( rc )); then  # a chain that died without a step failing, or one whose failure is in flight
      if mkdir "$run_tmp/failed" 2>/dev/null; then
        emit "FAIL  chain ${chain_names[i]} ended with status $rc without a failing step (logs: $logs)"
        post_status failure "chain ${chain_names[i]} ended with status $rc" || true
      fi
      exit 1
    fi
  done
  chain_pids=()
}

use_py() {  # python: that Python's uv environment and numba cache (caches outlive the run, one per Python)
  export UV_PYTHON=$1 UV_PROJECT_ENVIRONMENT="$work/.venv-$1" NUMBA_CACHE_DIR="$cache/numba-$1"
}

ready() { (( plan )) || : >"$run_tmp/$1.done"; }  # a chain tells the others a shared step is done
await() {  # name: wait for ready name (a stopping gate ends the wait: the next step refuses to start)
  (( plan )) && return 0
  until [[ -e $run_tmp/$1.done || -e $run_tmp/stopping ]]; do sleep 0.2; done
  return 0
}

if (( plan )); then
  # Nothing below the next `fi` that touches $logs, $work or the lock runs: only `step`, `skip`
  # and the prints say what would.
  if [[ $tier == direct ]]; then tier_note="direct tier; "; else tier_note=""; fi
  print "plan for $short (${tier_note}against ${base[1,7]}; $(print -r -- "$changed" | grep -c . || true) changed paths)"
  unscoped_note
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
  run_tmp=$(mktemp -d "${TMPDIR:-/tmp}/kiln-ci-run.XXXXXX")
  : >"$run_tmp/out.lock"
  # zsh skips the EXIT trap on a signal's default death: route them through exit. The EXIT trap
  # also stops every chain and step still running (a failed chain signals USR1: exit 1).
  trap 'stop_chains; rm -rf "$lock" "$run_tmp"' EXIT
  trap 'exit 143' TERM
  trap 'exit 130' INT
  trap 'exit 129' HUP
  trap 'exit 1' USR1

  if [[ -n $(git -C "$root" status --porcelain) && $rev == HEAD ]]; then
    print "note: uncommitted changes in $root are not tested; only commit $short is"
  fi

  print "local CI for $short in $work (logs: $logs)"
  [[ $tier != direct ]] || print "note  direct tier: only the tests that directly test the change run (--full: every test it can affect)"
  unscoped_note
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

# ci.yml and docs.yml, as chains that run side by side (the header says which, and what they
# share). One environment per Python, so neither re-syncs the other. 3.13 runs the GL-free tests
# type-checked, in $workers processes, a file to each (so tests that share a module's state stay
# together). 3.11 runs them unchecked, which is how sketches run and the only way Kiln's own
# messages for a wrong type are reached; but only the tests marked `kiln_messages` mean
# something there, so 3.11 collects the whole selection (every test file imports and
# parametrizes on 3.11) and runs just those. The `perf` timing guards run alone after, on both.
# With --full, 3.11 also runs the whole selection unchecked (as CI did), so per PR every GL-free
# test still runs on 3.11 once, in the mode sketches run in.
ci="not gpu and not audio and not slow"
# The gallery tests read docs/_site: while the docs chain renders it they would run or skip by who is
# faster. So when that chain runs (docs_runs, below) the windowless steps leave the file to its
# docs-gallery step, which runs it once, after the render; when it does not (--skip-docs, or a commit
# the table says no docs path reaches) nothing renders, there is no site in the clean checkout, and
# the windowless steps run the file as they did before: its unit tests run, its page tests skip.
nogallery=()
workers_311=$(( (workers + 1) / 2 ))
chain_lint() {
  use_py 3.13
  step install-3.13 uv sync --locked --all-extras  # every extra the commit has
  step python-3.13 uv run --no-sync python -c \
    "import sys; assert f'{sys.version_info[0]}.{sys.version_info[1]}' == '3.13', sys.version"
  ready py-3.13
  step lint uv run --no-sync ruff check src tests scripts examples
  step format uv run --no-sync ruff format --check src tests scripts examples
  step types uv run --no-sync pyright src
  step api-map uv run --no-sync python scripts/check_api_map.py
}

chain_313() {
  local py=3.13
  local -a mode=(checked env KILN_TYPECHECK=1)
  use_py $py
  await py-3.13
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
  # The classes the agents tests define compile on their first run, and again after any change
  # to kiln/agents (numba's key holds that code's source): 1-2 s each, which the creep guard
  # below would name. A class can only be warmed as its test defines it, so one pass over those
  # tests (the guard off), when their sources are not the ones the cache was last warmed for.
  local stamp="$NUMBA_CACHE_DIR/agents-tests.stamp" key
  if (( plan )); then  # whether the cache is stale is known only in the checkout
    emit "run   warm-classes-$py (only if the agents tests' numba cache is stale)"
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
  ready warm-done
  if (( docs_runs || docs_ref )); then await docs-reference; fi  # the tests read what quartodoc writes
  step "tests-${mode[1]}-$py" "${(@)mode[2,-1]}" uv run --no-sync pytest -q \
    -m "$ci and not perf" -n "$workers" --dist loadfile "${nogallery[@]}"
  # ci-agents-slow.yml ran these nightly and when the agents changed; here, when the commit
  # changes them against main (or with --all), with or without --full: the full gpu/slow step
  # below leaves exactly this set out (`agents_slow`, marked by tests/conftest.py). On 3.13, as
  # ci-agents-slow.yml ran them. The direct tier runs them as a chain of their own (chain_agents).
  if [[ $tier == affected ]] && scoped agents-slow; then
    run_agents_slow
  fi
}

run_agents_slow() {  # [workers]
  local n=${1:-$workers}
  local -a agent_files=(${(f)sc_files[agents-slow]})
  (( ${#agent_files} )) || agent_files=(tests/test_agents_class*.py)
  step -5 agents-slow uv run --no-sync pytest -q -m agents_slow -n "$n" --dist loadfile \
    "${agent_files[@]}"
}

# The direct tier's slow agent-class tests: beside tests-3.13, not after it (that chain was the
# longest), once the classes' kernels are warm, on half the workers: they are numba-heavy, and
# beside the windowless tests' full set a second full set of workers made timing-sensitive tests
# fail under load (the creep guard named five, a video test failed once at load 16).
chain_agents() {
  use_py 3.13
  await warm-done
  if scoped agents-slow; then run_agents_slow $workers_311; fi
}

# The window and audio steps run in their own environment (all extras and the docs group), under
# the 3.13 numba cache; the pixel, timing and audio steps are the last of the gate, alone.
window_env() {
  export UV_PYTHON=3.13 UV_PROJECT_ENVIRONMENT="$work/.venv-full" \
    NUMBA_CACHE_DIR="${KILN_CI_LOGS:-$HOME/.cache/kiln-ci}/numba-3.13"
}
window_install() {  # the direct tier's: installed only when a window or audio test is to run
  window_env
  if [[ ${sc_kind[full-gpu-slow]} == skip && ${sc_kind[full-audio]} == skip ]]; then
    skip window-install "no gpu, slow or audio test to run"
  else
    step window-install uv sync --locked --all-extras --group docs
  fi
}

chain_311() {
  local py=3.11
  local -a mode=(unchecked env KILN_TYPECHECK=0)
  use_py $py
  step "install-$py" uv sync --locked --all-extras  # every extra the commit has
  step "python-$py" uv run --no-sync python -c \
    "import sys; assert f'{sys.version_info[0]}.{sys.version_info[1]}' == '$py', sys.version"
  if [[ $tier == direct ]]; then
    # The direct tier runs no test on 3.11: every test file imports and collects there, which
    # is what a 3.11-only break (syntax, a library) shows up as.
    step "collect-$py" "${(@)mode[2,-1]}" uv run --no-sync pytest -q --collect-only \
      -m "$ci and not perf"
    left_out "tests-${mode[1]}-$py" "needs --full"
    left_out "tests-all-unchecked-$py" "needs --full"
    window_install  # the window and audio steps' environment, installed beside the other chains
    return 0
  fi
  step "warm-$py" "${(@)mode[2,-1]}" env KILN_AUDIO=offline uv run --no-sync python -c \
    "import kiln; kiln.Synth(); from kiln.sound import _engine, offline; offline.render(0.05)
from kiln.graphics import _tessellate_kernels; _tessellate_kernels.warm_up()"
  step "warm-agents-$py" "${(@)mode[2,-1]}" env KILN_AUDIO=offline uv run --no-sync python \
    scripts/warm_agents.py
  step "collect-$py" "${(@)mode[2,-1]}" uv run --no-sync pytest -q --collect-only \
    -m "$ci and not perf"
  if (( docs_runs )); then await docs-reference; fi  # the tests read what quartodoc writes
  step "tests-${mode[1]}-$py" "${(@)mode[2,-1]}" uv run --no-sync pytest -q \
    -m "$ci and not perf and kiln_messages" -n "$workers_311" --dist loadfile "${nogallery[@]}"
  if (( whole_311 )); then
    step "tests-all-unchecked-$py" "${(@)mode[2,-1]}" uv run --no-sync pytest -q \
      -m "$ci and not perf and not kiln_messages" -n "$workers_311" --dist loadfile "${nogallery[@]}"
  else
    left_out "tests-all-unchecked-$py" "needs --full"
  fi
}

# docs.yml: the reference, then every page from its frozen output. A page Quarto had to run
# again rewrites its _freeze, which CI's runners couldn't have done: that fails here. Its own
# numba cache: the render compiles beside the 3.11 tests, which use theirs.
chain_docs() {
  export UV_PYTHON=3.11 UV_PROJECT_ENVIRONMENT="$work/.venv-docs" NUMBA_CACHE_DIR="$cache/numba-docs"
  local what=docs; (( docs_runs )) || what=docs-api
  if (( ! plan )) && passed_before $what; then ready docs-reference; return 0; fi
  step docs-install uv sync --locked --extra sound --extra video --group docs
  step docs-reference zsh -c 'cd docs && rm -f reference/*.qmd(N) && uv run --no-sync quartodoc build'
  ready docs-reference
  if (( ! docs_runs )); then  # the direct tier, a src/kiln change and no docs file: the reference only
    if (( plan )); then
      emit "run   docs-objects"
    else
      local stale_index
      stale_index=$(git status --porcelain -- docs/objects.json)
      if [[ -n $stale_index ]]; then
        gate_fail "FAIL  docs-objects: the API index quartodoc rewrote is stale; re-run
      quartodoc build in your checkout and commit docs/objects.json" "stale docs/objects.json"
      fi
      emit "ok    docs-objects (the API index is what quartodoc builds)"
      remember $what
    fi
    return 0
  fi
  step docs-render zsh -c 'cd docs && KILN_BACKGROUND=1 KILN_CAMERA=none uv run --no-sync quarto render'
  if (( plan )); then
    emit "run   docs-site"
    emit "run   docs-freeze"
  else
    local -a missing=()
    local q built stale
    for q in $(git ls-files 'docs/*.qmd' | grep -v '/_'); do  # each authored page's own HTML
      [[ -f docs/_site/${${q#docs/}%.qmd}.html ]] || missing+=$q
    done
    built=$(find docs/_site -name '*.html' 2>/dev/null | wc -l | tr -d ' ')
    if [[ ! -f docs/_site/index.html ]] || (( ${#missing} )); then
      gate_fail "FAIL  docs-site: the render has no HTML for: ${missing[*]}" "docs render incomplete"
    fi
    emit "ok    docs-site ($built pages)"
    stale=$(git status --porcelain -- docs/_freeze docs/objects.json)
    if [[ -n $stale ]]; then
      gate_fail "FAIL  docs-freeze: these generated files are stale (pages Quarto re-ran, or the
      API index quartodoc rewrote); re-render in your checkout and commit them:
$(print -- "$stale" | sed 's/^/      /')" "stale docs _freeze"
    fi
    emit "ok    docs-freeze (every page rendered from its frozen output)"
  fi
  step docs-media zsh -c 'set -e; cd docs && for d in media tutorials/media assets; do
      mkdir -p "_site/$d"; cp -R "$d/." "_site/$d/"; done'
  step docs-gallery uv run --no-sync pytest -q tests/test_docs_gallery.py
  (( plan )) || remember $what
}

docs_runs=0  # the whole docs chain
docs_ref=0   # the API reference alone (the direct tier: src/kiln changed, no docs file did)
if (( ! docs )); then
  left_out docs "$( (( timing_only )) && print -- --timing || print -- --skip-docs )"
elif scoped docs; then
  if [[ ${sc_kind[docs]} == reference ]]; then docs_ref=1; else docs_runs=1; fi
fi
if (( docs_runs )); then
  nogallery=(--ignore=tests/test_docs_gallery.py)
fi
if (( tests )); then
  export KILN_SLOW_REPORT=1  # the tests' creep guard: names any non-slow test over 1 s (reports only)
fi
if (( ! plan )); then
  export PYTEST_ADDOPTS="-p no:cacheprovider ${PYTEST_ADDOPTS:-}"  # chains share the checkout's rootdir
  names=()
  if (( tests )); then names+=(lint-types tests-3.13 tests-3.11); fi
  if (( tests )) && [[ $tier == direct && ${sc_kind[agents-slow]} != skip ]]; then names+=(agents-slow); fi
  if (( docs_runs || docs_ref )); then names+=(docs); fi
  (( ! ${#names} )) || print "chains side by side: ${names[*]}"
fi
if (( tests )); then
  run_chain lint-types chain_lint
  run_chain tests-3.13 chain_313
  run_chain tests-3.11 chain_311
  if [[ $tier == direct ]]; then
    if [[ ${sc_kind[agents-slow]} == skip ]]; then scoped agents-slow || true; else run_chain agents-slow chain_agents; fi
  fi
else
  left_out tests "$( (( timing_only )) && print -- --timing || print -- --docs-only )"
fi
if (( docs_runs || docs_ref )); then run_chain docs chain_docs; fi
join_chains

NOT_TIMED="it measures time: scripts/ci_local.sh --timing, when the Mac is quiet"
if (( tests || timing_only )); then
  # The timing guards and the build, alone: nothing else runs while they measure.
  (( ! plan )) || print "chain alone: after the others, one step at a time"
  use_py 3.13
  if (( timing_only )); then step install-3.13 uv sync --locked --all-extras; fi
  if (( ! timing )); then
    skip perf "$NOT_TIMED"
  elif [[ $tier == direct ]]; then
    # On 3.13 only, and only the perf files that directly test the change (all of them when the
    # table cannot tell); an empty selection passes.
    if scoped perf; then
      perf_files=(${(f)sc_files[perf]})
      step -5 perf env KILN_TYPECHECK=1 uv run --no-sync pytest -q -m "$ci and perf" "${perf_files[@]}"
    fi
  else
    step perf-3.13 env KILN_TYPECHECK=1 uv run --no-sync pytest -q -m "$ci and perf"
    use_py 3.11
    step perf-3.11 env KILN_TYPECHECK=0 uv run --no-sync pytest -q -m "$ci and perf"
  fi
  (( timing_only )) || step build uv build --wheel --out-dir "$work/dist"
fi

# What GitHub's runners can't do: windows, the audio device, the slow tests. This is the one
# full-suite run a PR needs: with the steps above it covers every test, and the GL-free ones
# don't run again. The pixel tests run on a few workers; the steps that measure time run alone.
if (( full )); then
  export UV_PYTHON=3.13 UV_PROJECT_ENVIRONMENT="$work/.venv-full" \
    NUMBA_CACHE_DIR="${KILN_CI_LOGS:-$HOME/.cache/kiln-ci}/numba-3.13"
  # The window and audio steps run on what the scope table selects: all, a list of test files, or
  # nothing (and without both, the environment they need is not installed).
  if [[ ${sc_kind[full-gpu-slow]} == skip && ${sc_kind[full-audio]} == skip ]] && (( ! all )); then
    skip full-install "no gpu, slow or audio test to run"
  else
    step full-install uv sync --locked --all-extras --group docs
  fi
  # The slow agent-class tests are the agents-slow step's (above), not this one's.
  gpu_mark="(gpu or slow) and not audio"
  # Left out when the agents-slow step ran them, and when they aren't due (no agent changes).
  if (( tests )) || (( ! agents_slow )); then gpu_mark+=" and not agents_slow"; fi
  # One scope decision (full-gpu-slow), two steps: the tests that only compare pixels or values run
  # side by side on KILN_CI_GPU_WORKERS workers (default 3, one hidden window each), then the
  # `gpu_timing` tests (they measure time) run alone. An empty selection passes (step -5).
  gpu_workers=${KILN_CI_GPU_WORKERS:-3}
  for gpu_step in full-gpu-pixel full-gpu-timing; do
    sc_kind[$gpu_step]=${sc_kind[full-gpu-slow]}
    sc_reason[$gpu_step]=${sc_reason[full-gpu-slow]}
    sc_files[$gpu_step]=${sc_files[full-gpu-slow]}
  done
  if scoped full-gpu-pixel; then
    gpu_files=(${(f)sc_files[full-gpu-slow]})
    if scoped gpu-heavy; then :; else gpu_mark+=" and not gpu_heavy"; fi
    step -5 full-gpu-pixel env KILN_BACKGROUND=1 KILN_TEST_TAILS=1 uv run --no-sync pytest -q \
      -m "$gpu_mark and not gpu_timing" -n "$gpu_workers" --dist loadfile --durations=40 "${gpu_files[@]}"
    if (( timing )); then
      scoped full-gpu-timing
      step -5 full-gpu-timing env KILN_BACKGROUND=1 KILN_TEST_TAILS=1 uv run --no-sync pytest -q \
        -m "$gpu_mark and gpu_timing" --durations=40 "${gpu_files[@]}"
    else
      skip full-gpu-timing "$NOT_TIMED"
    fi
  else
    scoped full-gpu-timing || true
  fi
  if scoped full-audio; then
    audio_files=(${(f)sc_files[full-audio]})
    step -5 full-audio env KILN_BACKGROUND=1 uv run --no-sync pytest -q -m audio --durations=15 "${audio_files[@]}"
  fi
  # The long forms of tests that have a short one in the steps above (the mark `long`, left out
  # of every other selection): after the audio step, serial, as those tests were when whole.
  if (( all )); then
    step full-long env KILN_BACKGROUND=1 uv run --no-sync pytest -q -m long --durations=10
  else
    skip full-long "the long forms of the trimmed tests; --all runs them"
  fi
else
  # The direct tier: the same three steps on what directly tests the change (window-install, in
  # the 3.11 chain, set the environment up), the two that measure time first and alone, then the
  # pixel tests on their workers, with nothing else running.
  if (( ! tests && ! timing_only )); then  # --docs-only: the docs step alone, whatever the table selects
    for gpu_step in window-install full-gpu-timing full-audio full-gpu-pixel gpu-heavy; do
      left_out $gpu_step "--docs-only"
    done
    left_out full-long "needs --all"
  else
    if (( timing_only )); then window_install; else window_env; fi
    gpu_mark="(gpu or slow) and not audio"
    gpu_mark+=" and not agents_slow"  # the agents-slow chain runs them when due
    gpu_workers=${KILN_CI_GPU_WORKERS:-3}
    for gpu_step in full-gpu-pixel full-gpu-timing; do
      sc_kind[$gpu_step]=${sc_kind[full-gpu-slow]}
      sc_reason[$gpu_step]=${sc_reason[full-gpu-slow]}
      sc_files[$gpu_step]=${sc_files[full-gpu-slow]}
    done
    gpu_files=(${(f)sc_files[full-gpu-slow]})
    if [[ ${sc_kind[gpu-heavy]} == skip ]]; then gpu_mark+=" and not gpu_heavy"; fi
    if (( ! timing )); then
      skip full-gpu-timing "$NOT_TIMED"
    elif scoped full-gpu-timing; then
      step -5 full-gpu-timing env KILN_BACKGROUND=1 KILN_TEST_TAILS=1 uv run --no-sync pytest -q \
        -m "$gpu_mark and gpu_timing" --durations=40 "${gpu_files[@]}"
    fi
    if (( timing_only )); then
      left_out full-audio "--timing"
    elif scoped full-audio; then
      audio_files=(${(f)sc_files[full-audio]})
      step -5 full-audio env KILN_BACKGROUND=1 uv run --no-sync pytest -q -m audio --durations=15 "${audio_files[@]}"
    fi
    if (( timing_only )); then
      left_out full-gpu-pixel "--timing"
    elif scoped full-gpu-pixel; then
      scoped gpu-heavy || true
      step -5 full-gpu-pixel env KILN_BACKGROUND=1 KILN_TEST_TAILS=1 uv run --no-sync pytest -q \
        -m "$gpu_mark and not gpu_timing" -n "$gpu_workers" --dist loadfile --durations=40 "${gpu_files[@]}"
    else
      scoped gpu-heavy || true
    fi
    left_out full-long "needs --all"
  fi
fi

if (( plan )); then exit 0; fi
total=$(( SECONDS - gate_start ))
# What the pass covers, said in the line a merge decision reads: only the default tier's own checks
# (the direct tier) ran unless the change was one the gate raises.
label="direct tier, no timing"; (( full )) && label="full suite"
[[ -z $raised ]] || label="raised tier: every test but timing and the whole 3.11 run"
(( tests )) || label="docs only: no test ran"
(( ! timing_only )) || label="timing only"
(( docs || timing_only )) || label+="; docs skipped"
post_status success "passed on this Mac ($label) in $total s"
print "LOCAL CI PASSED $sha in $total s ($label)"
