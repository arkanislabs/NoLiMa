# Notice

The memory format and the compiler prompts in this directory are ported from WikiTrace:

- Source: https://github.com/yukyeongleee/wikitrace
- Commit: `dc06570f2fc69e20d36fede62128a806e35edfcd`
- License: Apache License 2.0, in `LICENSE` next to this file (Apache-2.0 section 4).

The files were modified: the prompts were adapted from a benchmark of interactive environments to answering
questions about a book with a `search` tool, and the corpus layout was rewritten to hold NoLiMa runs, with no
shell and no task-specific branches.

## Ported files

Upstream paths are under `src/wikitrace/memory/`.

| Here | Upstream |
| --- | --- |
| `prompts.py`, compiler prompts | `prompts/compiler/success.system.j2`, `failure.system.j2`, `_user.j2`, `success.user.j2`, `failure.user.j2`, `prompts/_shared.j2` |
| `prompts.py`, `MEMORY_BLOCK`, `DESCEND_BLOCK` | `prompts/memory_block.j2`, `prompts/descend.j2` |
| `prompts.py`, `render_inject`, `render_recommendation` | `insights.py` |
| `store.py`, compilation documents | `compiler.py` (`_render_env_*`) |
| `store.py`, insight documents and the three `_index.md` files | `insights.py`, `store.py`, `mount.py` |
