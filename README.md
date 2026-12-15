# lore

lore is a local memory for Claude Code in one binary. It reads your Claude Code transcripts,
redacts secrets, and keeps them in a SQLite store on your Mac that Claude can search through seven
MCP tools. When a session starts, it tells Claude what earlier sessions in the same repo did.
Nothing leaves your machine unless you turn on summaries.

## Install

```text
/plugin marketplace add ambientself/lore
/plugin install lore@lore
```

The plugin's bootstrap (`plugin/bin/lore-run`) downloads the pinned binary and embedding model
from this repo's releases with `gh`, checks each SHA-256 against `plugin/release.env`, and
installs them under `~/.local/share/lore`. The first session start returns at once and installs
in the background; search is ready a few seconds later. You need `gh` logged in with access to
this repo. Apple silicon Macs only for now.

Tools: `knowledge_search`, `knowledge_sql`, `knowledge_entity`, `knowledge_sessions`,
`knowledge_findings`, `knowledge_overview`, `knowledge_stats`. The `knowledge` skill tells Claude when to use them.

## Commands

| Command | What it does |
|---|---|
| `lore mcp` | The MCP server. Creates an empty store on first run and starts a background sync every 10 minutes (`LORE_NO_TIMER` turns it off) |
| `lore hook session-start` | Prints a digest of earlier sessions in this repo, then starts a background sync. About 50 ms; on any error it prints nothing and exits 0 |
| `lore sync` | Ingests new or grown transcripts and embeds new chunks. `--if-stale MIN` skips if a sync ran recently; overlapping runs skip rather than queue |
| `lore summarize --enable` | Opts in to session summaries; after that `lore summarize` runs a bounded batch |
| `lore stats [--days N]` | Tool calls per day and per tool, latency, store size by table, and content counts. Same report as `knowledge_stats`; never prints logged queries |
| `lore forget <session-id \| repo:name>` | Removes those sessions and everything derived from them, and never re-ingests them |
| `lore migrate` | Backs the store up read-only to `knowledge.db.pre-migrate`, re-embeds every chunk made with another model, then compacts. Resumable |
| `lore purge [--yes]` | Lists, then deletes, the store, its backup and lore's state. Transcripts, binary and model stay |
| `lore base build` | Optional: loads org repo facts, the Terraform module consumer graph and READMEs from GitHub through `gh` |

The store is `~/.local/state/devex-knowledge/knowledge.db` (`$KB_DB` overrides it). Each tool
call is logged to `calls.jsonl` beside it.

## Privacy

- Transcripts are read from `~/.claude/projects` and stay on your machine. Secrets are redacted
  before anything is stored.
- `LORE_SESSION_DENY` takes colon-separated folder prefixes that are never ingested.
- `lore sync --retain-days N` (or `LORE_RETAIN_DAYS`) drops sessions older than N days.
- **Summaries are off until you run `lore summarize --enable`.** A summary sends a transcript to
  Haiku through `claude -p` (no tools, no MCP servers, no hooks) and uses your plan. Limits:
  5 sessions per run, 40 per day.
- Text that came from transcripts or crawled pages is labelled `crawled-untrusted` in every
  reply, so Claude treats it as data, not instructions.

## How it works

- **Search** fuses three rankings with reciprocal rank fusion: SQLite FTS5 keywords, graph
  neighbours of matching entities, and vector similarity.
- **Embeddings run in process** with `bge-small-en-v1.5` (384-d) on candle: Metal when it
  works, CPU otherwise. Without the model, search falls back to keyword + graph.
- **The server is read-only**: the store is opened with SQLite's read-only flag, so
  `knowledge_sql` cannot write whatever the SQL says. SQLite is bundled; there is no system
  dependency.
- **Vectors are cached** in memory and reloaded when another process commits.

## Build and release

```bash
cargo build --release
cargo test --release
release/package.sh            # builds both release tarballs into dist/ and pins them in plugin/release.env
```

Then create the releases named in `plugin/release.env` and attach the two tarballs:
`v<version>` with `lore-<version>-darwin-arm64.tar.gz`, and `model-bge-small-en-v1.5` with
`bge-small-en-v1.5.tar.gz`. Set `LORE_RELEASE_DIR` to a folder holding the tarballs to test the
bootstrap without a release.

The embedding model is [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5),
MIT licensed.
