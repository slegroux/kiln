# kiln: notes for agents

## Test runs that can hang or leak

On 2026-10-10 a mutation-test pytest run hung with a memory leak, grew to 80 GB over 5 hours, and filled the disk with swap. Another session kept about 30 full clones of the repo in its scratchpad (10 GB).

- pytest has a 300 s per-test timeout (`[tool.pytest.ini_options]` in `pyproject.toml`). Never pass `--timeout=0` or `-p no:timeout`. To give one test longer, mark it `@pytest.mark.timeout(N)`.
- For mutation testing, probes, and benchmark loops, also pass `-x` and a tighter `--timeout` (60 is plenty for a single test file), so a broken mutant fails fast instead of hanging.
- Stopping a background shell doesn't stop the `uv run` → `python` processes under it. After you stop one, run `pgrep -fl pytest` and kill any processes it leaves behind.
- Make scratch copies of the repo with `git worktree add` or a shallow clone. Reuse one copy across review passes, and delete it when the pass is done. Never leave a copy per iteration.
