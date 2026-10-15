#!/bin/zsh
# Publishes this checkout's rendered docs to one fixed local address.
#
# Whatever checkout or worktree you render in, the result lands in the same
# folder and is served at the same URL, so the browser tab never changes:
#
#   scripts/docs_publish.sh                  # publish docs/_site as it is
#   scripts/docs_publish.sh --render         # re-render what changed, then publish
#   scripts/docs_publish.sh --render --dry-run   # list what --render would re-render
#   scripts/docs_publish.sh --full           # quartodoc build + render every page
#   scripts/docs_publish.sh --page tutorials/gui.qmd [--page ...]   # just these pages
#
# --render is incremental, like make. A page is re-rendered when its .qmd, or its
# frozen output (_freeze/<page>/execute-results/html.json), is newer than its HTML
# in _site, or when it has no HTML yet. quartodoc rewrites every reference page on
# each build, so files it rewrites unchanged get their old timestamps back and only
# reference pages whose content changed are re-rendered. Site-wide inputs
# (_quarto.yml, _sidebar.yml, the theme .scss, the Lua filters, assets/) touch every page's chrome,
# so a change to one of them, or no rendered site yet, falls back to a full render.
# Pages with code cells are frozen: a page's code runs again only when its .qmd changed
# (its frozen hash no longer matches); otherwise the frozen output is reused.
# So a change to kiln itself or to docs/_render.py re-renders nothing on its own: delete
# _freeze/<page> (or all of _freeze) to re-execute those pages. More than 30
# stale pages (max_pages), a deleted or renamed page, or a site-wide input also fall back to a full
# render; --full forces one. After any render, frozen figures that no page references
# any more are deleted (Quarto leaves them behind); commit those deletions too.
#
# The folder is $KILN_DOCS_DIR (default ~/.local/share/kiln-docs) and the
# server listens on 127.0.0.1:$KILN_DOCS_PORT (default 4040). The server
# (scripts/docs_server.py, which serves the byte ranges Safari needs for video)
# starts in the background when the port is free; it lasts until logout or
# reboot, and the next publish restarts it.
# The page /published.txt says which branch and commit is being shown. A _site missing
# any page's HTML is never published, since it would replace the shared site.
set -euo pipefail

self=$0
root=${0:A:h:h}
docs="$root/docs"
site="$docs/_site"
stamp="$site/.render-stamp"
max_pages=30
dest=${KILN_DOCS_DIR:-$HOME/.local/share/kiln-docs}
port=${KILN_DOCS_PORT:-4040}
url="http://localhost:$port"

usage() {
  print -u2 "usage: $self [--render [--dry-run] | --full | --page FILE.qmd ...]"
  exit 2
}

mode=publish
dry_run=0
pages=()
set_mode() {
  [[ $mode == publish || $mode == $1 ]] || usage  # one of --render, --full, --page
  mode=$1
}
while (( $# )); do
  case $1 in
    --render) set_mode render ;;
    --full) set_mode full ;;
    --dry-run) dry_run=1 ;;
    --page)
      (( $# >= 2 )) || usage
      set_mode page
      # Accept docs/x.qmd, ./docs/x.qmd, an absolute path or a docs-relative path.
      p=$2
      [[ $p == /* || -f $p ]] && p=${p:A}
      pages+=(${${p#$docs/}#docs/})
      shift
      ;;
    *) usage ;;
  esac
  shift
done
(( dry_run )) && [[ $mode != render ]] && usage

# The site needs Quarto 1.7 or later: older versions ignore the .light-content and
# .dark-content classes, so both theme logos would show on every page.
min_quarto=1.7
require_quarto() {
  local v
  autoload -Uz is-at-least
  v=$(quarto --version 2>/dev/null) && [[ -n $v ]] || { print -u2 "Not rendering: quarto is not installed (need $min_quarto or later)."; exit 1; }
  if ! is-at-least $min_quarto $v; then
    print -u2 "Not rendering: quarto $v is older than $min_quarto. Install the latest from https://quarto.org/docs/download/"
    exit 1
  fi
}
# A dry run renders nothing, so any Quarto will do for it.
[[ $mode == publish ]] || (( dry_run )) || require_quarto

# The stamp takes the time the page render *started*, so a site-wide edit made while a
# long render runs is still newer than the stamp next time. quartodoc runs first and
# keeps the timestamps of files it rewrites unchanged; the start time is taken after it,
# because it rewrites _sidebar.yml, a site-wide input, and would otherwise make every
# later --render a full one.
full_render() {
  local started
  quartodoc_keep_unchanged
  started=$(mktemp)
  (cd "$docs" && KILN_BACKGROUND=1 uv run quarto render)
  touch -r "$started" "$stamp"
  rm -f "$started"
  prune_orphans
}

# Deletes frozen figures no page output references any more. A page that re-executes
# writes its figures afresh (cell-N-output-1.png, numbered by cell), but Quarto never
# removes the ones it stopped writing, so they pile up in _freeze, get committed and
# count against the docs budget (tests/test_docs_budget.py). Pruned files show up as
# deletions in git status; commit them with the render.
prune_orphans() {
  local results dir f n=0
  for results in "$docs"/_freeze/**/execute-results/html.json(N.); do
    dir=${results:h:h}/figure-html
    [[ -d $dir ]] || continue
    for f in "$dir"/*(N.); do
      if ! grep -qF "${f:t}" "$results"; then
        rm -f -- "$f"
        n=$(( n + 1 ))
        print "pruned ${f#$docs/} (no longer referenced)"
      fi
    done
  done
  (( n )) && print "Pruned $n orphaned figure(s); commit the deletions with the render."
  return 0
}

# Copies the media and assets into _site, so hand-edited media publish even when
# no page re-renders (a single-page render doesn't copy them either).
sync_media() {
  local dir
  for dir in media tutorials/media assets; do
    [[ -d $docs/$dir ]] && rsync -a "$docs/$dir/" "$site/$dir/"
  done
  return 0
}

# Quarto runs a page's code on every single-file render (freezing only covers whole-
# project renders). A frozen output whose hash (the md5 of the .qmd) matches the source
# is still valid, so those pages render with --use-freezer and don't execute.
render_pages() {
  local page frozen flags
  for page in "$@"; do
    frozen="$docs/_freeze/${page%.qmd}/execute-results/html.json"
    flags=()
    if [[ -f $frozen ]] && grep -q "\"hash\": \"$(md5 -q "$docs/$page")\"" "$frozen"; then
      flags=(--use-freezer)
      print "rendering $page (frozen output)"
    elif [[ -f $frozen ]]; then
      print "rendering $page (source changed: running its code)"
    else
      print "rendering $page"
    fi
    (cd "$docs" && KILN_BACKGROUND=1 uv run quarto render "$page" "${flags[@]}")
  done
  prune_orphans
}

# Runs quartodoc, then gives every file it rewrote with the same content its old
# timestamp back, so the staleness check below sees only real changes.
quartodoc_keep_unchanged() {
  local before built=0
  before=$(mktemp -d)
  {
    [[ -d $docs/reference ]] && cp -Rp "$docs/reference" "$before/"
    local f
    for f in _sidebar.yml objects.json; do
      [[ -f $docs/$f ]] && cp -p "$docs/$f" "$before/$f"
    done
    # quartodoc never deletes pages it no longer writes (old per-name pages), so
    # clear them first; the copy above restores the timestamps of identical ones.
    rm -f "$docs"/reference/*.qmd(N)
    # `build && { ... }`, not a bare command: under `set -e` a failing build would exit
    # the shell without running the always block below.
    (cd "$docs" && uv run quartodoc build) && {
      local new old
      for new in "$docs"/reference/*(N.) "$docs/_sidebar.yml" "$docs/objects.json"; do
        old="$before/${new#$docs/}"
        if [[ -f $old ]] && cmp -s "$new" "$old"; then
          touch -r "$old" "$new"
        fi
      done
      built=1
    }
  } always {
    # A failed build (or Ctrl-C) must not leave reference/ emptied with its timestamps
    # gone, or the next --render sees every page as changed and renders them all.
    if (( ! built )); then
      rm -f "$docs"/reference/*.qmd(N)
      [[ -d $before/reference ]] && cp -Rp "$before/reference/." "$docs/reference/"
      for f in _sidebar.yml objects.json; do
        [[ -f $before/$f ]] && cp -p "$before/$f" "$docs/$f"
      done
    fi
    rm -rf "$before"
  }
  (( built ))
}

# Prints each page whose .qmd or frozen output is newer than its HTML.
stale_pages() {
  local qmd rel base html frozen
  for qmd in "$docs"/**/*.qmd(N.); do
    rel=${qmd#$docs/}
    [[ $rel == _site/* || $rel == _freeze/* || $rel == .quarto/* || ${rel:t} == _* ]] && continue
    base=${rel%.qmd}
    html="$site/$base.html"
    frozen="$docs/_freeze/$base/execute-results/html.json"
    if [[ ! -f $html || $qmd -nt $html || ( -f $frozen && $frozen -nt $html ) ]]; then
      print -- "$rel"
    fi
  done
}

# Prints why a full render is needed (nothing when it isn't): no site yet, a site-wide
# input newer than the last render, or a page in _site whose source is gone.
full_render_reason() {
  if [[ ! -f $stamp || ! -f $site/index.html ]]; then
    print "no rendered site yet"
    return
  fi
  local f
  for f in "$docs/_quarto.yml" "$docs/_sidebar.yml" "$docs"/*.scss(N.) "$docs"/*.lua(N.) "$docs"/assets/**/*(N.); do
    if [[ $f -nt $stamp ]]; then
      print "${f#$docs/} changed"
      return
    fi
  done
  local html base
  for html in "$site"/**/*.html(N.); do
    base=${${html#$site/}%.html}
    [[ $base == site_libs/* || -f $docs/$base.html ]] && continue  # copied, not rendered
    if [[ ! -f $docs/$base.qmd ]]; then
      print "$base.qmd was deleted or renamed"
      return
    fi
  done
}

case $mode in
  full)
    full_render
    ;;
  page)
    [[ -f $site/index.html ]] || { print -u2 "No rendered docs in $site; run --render first."; exit 1; }
    for p in "${pages[@]}"; do
      [[ -f $docs/$p ]] || { print -u2 "No such page: docs/$p"; exit 1; }
    done
    render_pages "${pages[@]}"
    ;;
  render)
    reason=$(full_render_reason)
    if (( dry_run )); then
      if [[ -n $reason ]]; then
        print "would do a full render: $reason"
      else
        stale=("${(@f)$(stale_pages)}")
        stale=(${stale:#})
        if (( ${#stale} > max_pages )); then
          print "would do a full render: ${#stale} pages changed (more than $max_pages)"
        elif (( ${#stale} )); then
          print "would re-render (reference pages quartodoc would rewrite are not listed yet):"
          print -l -- "  "${^stale}
        else
          print "nothing to re-render (reference pages are checked when quartodoc runs)"
        fi
      fi
      exit 0
    fi
    if [[ -n $reason ]]; then
      print "Full render: $reason (use --full to force one)."
      full_render
    else
      quartodoc_keep_unchanged
      reason=$(full_render_reason)
      stale=("${(@f)$(stale_pages)}")
      stale=(${stale:#})
      if [[ -n $reason ]]; then
        print "Full render: $reason."
        full_render
      elif (( ${#stale} > max_pages )); then
        print "Full render: ${#stale} pages changed (more than $max_pages)."
        full_render
      elif (( ${#stale} )); then
        print "Re-rendering ${#stale} changed page(s)."
        render_pages "${stale[@]}"
      else
        print "Nothing changed since the last render."
      fi
    fi
    ;;
esac

[[ -d $site ]] && sync_media

if [[ ! -f $site/index.html ]]; then
  print -u2 "No rendered docs in $site; run with --render, or render first."
  exit 1
fi

# Every checkout publishes to the same folder with rsync --delete, so a partial _site
# (a page rendered by hand with `quarto render page.qmd`) would replace the whole site.
# Refuse unless every page has its HTML.
missing=()
for qmd in "$docs"/**/*.qmd(N.); do
  rel=${qmd#$docs/}
  [[ $rel == _site/* || $rel == _freeze/* || $rel == .quarto/* || ${rel:t} == _* ]] && continue
  [[ -f $site/${rel%.qmd}.html ]] || missing+=("$rel")
done
if (( ${#missing} )); then
  print -u2 "Not publishing: $site is missing ${#missing} page(s), e.g. ${missing[1,5]}."
  print -u2 "Publishing it would replace the shared site with a partial one. Run with --render."
  exit 1
fi

mkdir -p "$dest"
rsync -a --delete --exclude .render-stamp "$site/" "$dest/"
branch=$(git -C "$root" branch --show-current 2>/dev/null || true)
commit=$(git -C "$root" rev-parse --short HEAD 2>/dev/null || true)
dirty=$(git -C "$root" status --porcelain 2>/dev/null | wc -l | tr -d ' ')
state=${commit:-unknown}
[[ $dirty != 0 ]] && state+=" (+$dirty uncommitted files)"
{
  print "branch: ${branch:-detached}"
  print "commit: $state"
  print "from: $root"
  print "at: $(date '+%Y-%m-%d %H:%M:%S')"
} >"$dest/published.txt"

if ! lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1; then
  nohup python3 "$root/scripts/docs_server.py" "$dest" "$port" >/dev/null 2>&1 &
  disown
  sleep 0.5
fi

print "Published ${branch:-detached}@${commit:-?} from $root"
print "$url  (refresh the open tab)"
