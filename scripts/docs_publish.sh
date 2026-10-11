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
# (_quarto.yml, _sidebar.yml, the brand .scss, assets/) touch every page's chrome,
# so a change to one of them, or no rendered site yet, falls back to a full render.
# Pages with code cells are frozen: a page re-executes only when its own .qmd changed.
#
# The folder is $KILN_DOCS_DIR (default ~/.local/share/kiln-docs) and the
# server listens on 127.0.0.1:$KILN_DOCS_PORT (default 4040). The server
# (scripts/docs_server.py, which serves the byte ranges Safari needs for video)
# starts in the background when the port is free; it lasts until logout or
# reboot, and the next publish restarts it.
# The page /published.txt says which branch and commit is being shown.
set -euo pipefail

self=$0
root=${0:A:h:h}
docs="$root/docs"
site="$docs/_site"
stamp="$site/.render-stamp"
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
while (( $# )); do
  case $1 in
    --render) mode=render ;;
    --full) mode=full ;;
    --dry-run) dry_run=1 ;;
    --page)
      (( $# >= 2 )) || usage
      mode=page
      pages+=(${2#docs/})
      shift
      ;;
    *) usage ;;
  esac
  shift
done
(( dry_run )) && [[ $mode != render ]] && usage

full_render() {
  (cd "$docs" && uv run quartodoc build && KILN_BACKGROUND=1 uv run quarto render)
  touch "$stamp"
}

render_pages() {
  local page
  for page in "$@"; do
    print "rendering $page"
    (cd "$docs" && KILN_BACKGROUND=1 uv run quarto render "$page")
  done
  # A single-page render doesn't copy the project's media; keep _site's copy current.
  local dir
  for dir in media tutorials/media assets; do
    [[ -d $docs/$dir ]] && rsync -a "$docs/$dir/" "$site/$dir/"
  done
  return 0
}

# Runs quartodoc, then gives every file it rewrote with the same content its old
# timestamp back, so the staleness check below sees only real changes.
quartodoc_keep_unchanged() {
  local before
  before=$(mktemp -d)
  [[ -d $docs/reference ]] && cp -Rp "$docs/reference" "$before/"
  local f
  for f in _sidebar.yml objects.json; do
    [[ -f $docs/$f ]] && cp -p "$docs/$f" "$before/$f"
  done
  (cd "$docs" && uv run quartodoc build)
  local new old
  for new in "$docs"/reference/*(N.) "$docs/_sidebar.yml" "$docs/objects.json"; do
    old="$before/${new#$docs/}"
    [[ -f $old ]] && cmp -s "$new" "$old" && touch -r "$old" "$new"
  done
  rm -rf "$before"
}

# Prints each page whose .qmd or frozen output is newer than its HTML.
stale_pages() {
  local qmd rel base html frozen
  for qmd in "$docs"/**/*.qmd(N.); do
    rel=${qmd#$docs/}
    [[ $rel == _site/* || $rel == _freeze/* || $rel == .quarto/* ]] && continue
    base=${rel%.qmd}
    html="$site/$base.html"
    frozen="$docs/_freeze/$base/execute-results/html.json"
    if [[ ! -f $html || $qmd -nt $html || ( -f $frozen && $frozen -nt $html ) ]]; then
      print -- "$rel"
    fi
  done
}

# True when a site-wide input changed since the last render (or there is none).
site_wide_changed() {
  [[ -f $stamp && -f $site/index.html ]] || return 0
  local f
  for f in "$docs/_quarto.yml" "$docs/_sidebar.yml" "$docs"/*.scss(N.) "$docs"/assets/**/*(N.); do
    [[ $f -nt $stamp ]] && return 0
  done
  return 1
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
    if (( dry_run )); then
      if site_wide_changed; then
        print "full render (no rendered site yet, or a site-wide input changed)"
      else
        print "would re-render (reference pages not yet rebuilt by quartodoc are not listed):"
        stale_pages | sed 's/^/  /'
      fi
      exit 0
    fi
    if site_wide_changed; then
      print "Site-wide input changed (or no site yet): full render."
      full_render
    else
      quartodoc_keep_unchanged
      if site_wide_changed; then
        print "The reference sidebar changed: full render."
        (cd "$docs" && KILN_BACKGROUND=1 uv run quarto render)
        touch "$stamp"
      else
        stale=("${(@f)$(stale_pages)}")
        stale=(${stale:#})
        if (( ${#stale} )); then
          print "Re-rendering ${#stale} changed page(s)."
          render_pages "${stale[@]}"
        else
          print "Nothing changed since the last render."
        fi
      fi
    fi
    ;;
esac

if [[ ! -f $site/index.html ]]; then
  print -u2 "No rendered docs in $site; run with --render, or render first."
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
