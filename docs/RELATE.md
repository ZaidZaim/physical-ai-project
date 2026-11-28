# Embedded Relate: the robot's memory in one file

[Relate](https://relatedb.ai) is Neo4j's open-source **embedded** graph database: Cypher, no server, no signup, in-process. This
integration lets the PuppyPi's whole world model live in a single `.rl` file next to the app instead of in Aura over the network.

```powershell
pip install "relate-db"                      # Python 3.9+; or: uv pip install relate-db
$env:RELATE_PATH = "./logs/puppy.rl"         # or RELATE_PATH=... in .env. Unset = Neo4j/Aura as before
puppy-mind seed --yes eval/scenarios/booth.json
python eval/verify_graph.py                  # 24 checks of the world model, on whichever store is configured
python eval/bench_memory.py                  # ingest and read latency
```

`RELATE_PATH` accepts a file (`*.rl`), a directory, or `:memory:`. Everything that used `Memory` (the brain, the Q&A agent, the
graph views, `nams-sync`, `export-tour`) goes through `open_memory()` and gets Relate when it is set.

## How it is built

`graph.py` talks to the database through two methods, `_read` and `_write` (plus `_write_tx` for the one multi-statement
transaction). `relate_store.RelateMemory` subclasses `Memory`, keeps **every query, the ingestion logic and all read tools
unchanged**, and swaps only those methods for an embedded Relate connection. So Neo4j and Relate answer from the same Cypher; the
only difference is where it runs.

Relate's connection belongs to the thread that opened it, and this app writes from background threads (NAMS mirroring, the Q&A
agent). The connection therefore lives on one worker thread and queries are queued to it; a multi-statement write runs as one
transaction there (rolled back on error, tested).

## What changed in the shared code (all behaviour-preserving for Neo4j)

| Finding | Change |
|---|---|
| Relate's `randomUUID()` is a **time-ordered v7 UUID**: `substring(randomUUID(), 0, 8)` is the same for every id made in the same minute, so the second place broke the `placeId` uniqueness constraint | `right(randomUUID(), 8)` (the random tail), valid and equally random on Neo4j |
| `record_exchange` used the Neo4j driver's `session.execute_write` directly | the queries are collected and run through `_write_tx`, one transaction on either engine |
| Relate returns temporal values as `Temporal(kind, text)` objects, not Python datetimes | converted to ISO strings in the adapter (what `toString()` already gave) |
| `init_booth_schema` only tolerated Neo4j's `ClientError` | `RelateMemory` has its own tolerant version; a skipped constraint is listed in `skipped_schema` (empty today: all constraints and indexes were accepted) |
| `eval/verify_graph.py` expected 6 nodes in the graph view; it has shown 7 since the robot's position node was added (3b540f5) | expectation updated; the script now follows `RELATE_PATH` |

Worked **without any change**: `MERGE ... ON CREATE SET`, `UNWIND`, `CALL (c) { ... }` subqueries, pattern comprehensions,
`count { ... }` subqueries, `EXISTS { ... }`, `FOREACH`, `shortestPath`, `datetime()`, `toString(datetime)`, `collect`, list slicing,
uniqueness constraints and range indexes.

## Verified (2026-11-28, Windows 11, Python 3.11, relate-db 1.4.0)

* `tests/test_relate_store.py`: 15 tests. Ingestion with identity matching, `possibly_gone` after three misses, relation history,
  `changes_since`, places, adjacency routing, merge and split, duplicate consolidation, conversation + reasoning memory, booth
  encounters, graph views, `reset`, transaction rollback, **a store file that survives a restart**, and the repo's own
  `seed` + `verify_graph.py` end to end through the real CLI.
* `eval/verify_graph.py` on a Relate file seeded with the booth scenario: all checks pass.
* The 263 existing tests still pass, except that `test_drive` / `test_navigate` contain timing-dependent tests that fail on some
  runs. They do the same on the untouched base commit (3 of 6 runs of those two files), so this change did not cause it.
  `test_brain_places.py` also sets `PUPPY_FAKE_MEMORY` in `os.environ` for good, which leaks into later tests.

### Speed (`eval/bench_memory.py`, same laptop, store in a temp file)

| Relate, embedded | p50 | p95 |
|---|---:|---:|
| one camera frame ingested (identity matching + ~10 writes) | 24 ms | 51 ms |
| `find_object` | 3 ms | 14 ms |
| `related_objects` | 3 ms | 4 ms |
| `current_view` | 4 ms | 6 ms |
| `changes_since` ("what changed?") | 5 ms | 8 ms |
| `location_summary` | 6 ms | 18 ms |
| `RETURN 1` (the floor) | 0.1 ms | 0.5 ms |

A 60-frame session is 428 KiB on disk.

**Not measured:** the same numbers on Aura (the instance was not reachable from this machine when the benchmark ran; run
`python eval/bench_memory.py --neo4j` for a read-only comparison) and **anything on the Raspberry Pi**. For scale, `booth_graph.py`
records that an Aura round trip took about 1 s from the booth, and one ingested frame is about ten round trips; that is a note in the
code, not a benchmark from this work.

## Not verified yet

1. **The Raspberry Pi.** `relate-db` publishes a Linux `aarch64` wheel for Python 3.9+ (checked with a dry-run install), but the
   PuppyPi runs ROS1, which usually means Ubuntu 20.04 and **Python 3.8, which `relate-db` does not support**. On the robot:
   `python3 --version`, then `python3 -m pip install relate-db`. If it is 3.8, options are a newer Python (deadsnakes/pyenv/uv) or
   running the brain on the laptop and keeping the file there. Then `python eval/bench_memory.py` on the robot gives the real numbers.
2. **Vector / hybrid retrieval.** The Relate pages read for this work describe "relationships and similarity together" but I found
   no vector-index syntax, so nothing here uses it.
3. **What the Neo4j ClientError paths hide:** a Relate error type differs from Neo4j's; only the schema setup was adapted.
4. The license of the `relate` crate/package was not read; check <https://github.com/relatedb/relate> before redistributing.

## Hackathon: Relate by Neo4j (Devpost)

See [DEVPOST.md](DEVPOST.md) for the submission text and checklist.
