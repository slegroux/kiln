#!/bin/zsh
# Publishes this checkout's rendered docs to one fixed local address.
#
# Whatever checkout or worktree you render in, the result lands in the same
# folder and is served at the same URL, so the browser tab never changes:
#
#   scripts/docs_publish.sh            # publish docs/_site as it is
#   scripts/docs_publish.sh --render   # quartodoc build + quarto render first
#
# The folder is $KILN_DOCS_DIR (default ~/.local/share/kiln-docs) and the
# server listens on 127.0.0.1:$KILN_DOCS_PORT (default 4040). The server
# (scripts/docs_server.py, which serves the byte ranges Safari needs for video)
# starts in the background when the port is free; it lasts until logout or
# reboot, and the next publish restarts it.
# The page /published.txt says which branch and commit is being shown.
set -euo pipefail

root=${0:A:h:h}
dest=${KILN_DOCS_DIR:-$HOME/.local/share/kiln-docs}
port=${KILN_DOCS_PORT:-4040}
url="http://localhost:$port"

if [[ ${1:-} == --render ]]; then
  (cd "$root/docs" && uv run quartodoc build && KILN_BACKGROUND=1 uv run quarto render)
elif [[ $# -gt 0 ]]; then
  print -u2 "usage: $0 [--render]"
  exit 2
fi

site="$root/docs/_site"
if [[ ! -f $site/index.html ]]; then
  print -u2 "No rendered docs in $site; run with --render, or render first."
  exit 1
fi

mkdir -p "$dest"
rsync -a --delete "$site/" "$dest/"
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
