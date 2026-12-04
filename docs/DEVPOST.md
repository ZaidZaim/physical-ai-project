# Relate by Neo4j Hackathon: submission draft

Hackathon: <https://relate.devpost.com/> ("Context, connected."). Rules read 2026-11-28; Devpost is the official reference.
**Submissions close Dec 11, 2026, 6:00 pm PST.**

## Read first: eligibility

The official rules (section on eligibility) say **Neo4j employees cannot enter or win** (the overview page is softer and says they
may participate but not win; the rules control). If the person submitting works at Neo4j, this entry is not eligible and should not
be submitted as a competing entry. Check with hackathons@neo4j.com before doing any of the steps below. Nothing has been submitted.

Other conditions to confirm before submitting:

* **Prior work.** The project started on 2026-10-13, before the contest opened (Nov 11). Reusing earlier code is allowed only if it
  is **disclosed**, and only work done during the contest period is judged. The text below discloses it; the judged work is the
  Relate integration (`relate_store.py`, the `graph.py` portability changes, tests, benchmark, docs).
* **Repo.** Must be public and carry the GitHub topic **`relate`** (suggested: also `relate-neo4j-hackathon`). The repo is public
  but has **no topics yet**. Adding them is a change to a public repo, so it is left to you.
* **Persistent store.** In-memory data does not count. Commit or attach a sample `.rl` store (generate with the command below).
* **Video** (max 2 minutes, own work, viewable without login) or a working demo link.
* **Keys.** Judges bring their own LLM keys. The README must name the provider/model and where the key goes (OpenAI, `OPENAI_API_KEY`
  in `.env`; vision `gpt-4o`, chat `gpt-4o`). The Relate path itself needs no key.
* **Experimental features** may change: say which Relate capabilities are used (below).

## Repository link for the form

The Relate work stays on its own branch (not merged into `main`):
<https://github.com/ZaidZaim/physical-ai-project/tree/claude/neo4j-relate-db-integration-f63b33>
The repo is public and tagged `relate` and `relate-neo4j-hackathon`. Keep the branch in place until winners are announced (Dec 17).

## Title

Puppy Mind: a robot dog that remembers, with Relate on board

## Tagline

A quadruped robot keeps its whole world model, what is where, what sits on what, what disappeared, in one embedded Relate file.

## Description (draft)

Puppy Mind is physical AI for the Hiwonder PuppyPi, a small quadruped robot. Every camera frame becomes structured facts: objects with
a stable identity, where they are, and spatial relations (`ON`, `INSIDE`, `NEXT_TO`, ...) that are temporal edges with `since`,
`until` and `endedBy`. Objects that stop being seen become `possibly_gone` (never "deleted") after repeated misses, and relations end
with a reason. You ask in plain language, "what is on the table?", "what changed since this morning?", "where did you last see the
red backpack?", and an agent answers only from the graph, with the facts and timestamps it used.

**Why connected context matters here.** The answers are relationships over time, not nearest neighbours: a laptop was *on* the table,
the relation *ended* because the laptop stopped being detected, a similar laptop appeared in another room and is recorded as a
*possible move*, never a fact. Rooms are learned and linked by adjacency so the robot can give a route. A vector store cannot say
"this relation ended because of that".

**What is new for this hackathon.** The graph used to live in Neo4j Aura, a network hop of about a second at a conference booth. Now
the same world model runs on **embedded Relate**: one `.rl` file, no server, no signup, queries in-process. The integration is a
subclass that swaps two methods; every Cypher query, the identity matching and all read tools are unchanged. The port also turned up
real engine differences (below), which are fixed in the shared code.

### How the project uses Relate

* **Mode: a single file (`.rl`)** (`RELATE_PATH=./logs/puppy.rl`). A robot's memory should be one portable file it carries with it and
  you can copy, inspect with the `relate` CLI, or delete. A directory store and `:memory:` also work (`:memory:` for tests only).
* Embedded Python (`relate-db` 1.4.0), Cypher with parameters, uniqueness constraints and range indexes, explicit transactions
  (conversation + reasoning memory is written as one transaction, rollback tested), `shortestPath` for room routes, subqueries,
  pattern comprehensions.
* Where the data lives: `logs/puppy.rl` (a sample store from the scripted booth scenario is committed as `sample/puppy.rl`).
* Not used: Bolt/HTTP, MCP, WebAssembly, vector/hybrid retrieval.

### Prior work (disclosure)

Puppy Mind (perception, Neo4j Aura world model, Q&A agent, booth host, NAMS agent memory) was built from 2026-10-13, before the
contest. Built **during** the contest and judged: the embedded Relate store, the portability changes in `graph.py`, 15 new tests, the
benchmark script, and the docs.

### What it was like to port (findings)

* Relate's `randomUUID()` is a time-ordered v7 UUID. `substring(randomUUID(), 0, 8)` repeats within a minute, so the second place broke
  a uniqueness constraint. Using the random tail fixed it on both engines.
* Temporal values come back as typed objects, not Python datetimes.
* A connection belongs to one thread, so the app's background threads talk to a worker that owns it.
* Everything else the app uses ran unchanged, including `CALL (x) { ... }` subqueries and `count { }` / `EXISTS { }`.

### Measured (Windows laptop; not yet the Pi)

One camera frame ingested (identity matching plus about ten writes): **24 ms p50**. Read tools: **2 to 6 ms p50**. 60 frames fit in
428 KiB. No Aura comparison run yet, no Raspberry Pi run yet: do not claim either until `eval/bench_memory.py` has been run on
those. (`booth_graph.py` records Aura round trips of about 1 s at the booth.)

### AI tools used

OpenAI `gpt-4o` for vision and the Q&A agent; OpenAI speech models at the booth; Claude Code assisted with writing and testing this
integration.

## Built with

Relate (embedded, Python), Python, FastAPI, OpenAI, ROS1 / rosbridge, Hiwonder PuppyPi. Optional: Neo4j Aura, NAMS.

## Setup for judges (put this in the README)

```powershell
git clone -b claude/neo4j-relate-db-integration-f63b33 https://github.com/ZaidZaim/physical-ai-project ; cd physical-ai-project
uv venv ; uv pip install -e ".[dev]"            # includes relate-db
$env:RELATE_PATH = "./logs/puppy.rl"
puppy-mind seed --yes eval/scenarios/booth.json   # no robot, no OpenAI key needed
python eval/verify_graph.py                       # ALL PASS
python eval/bench_memory.py
relate --database ./logs/puppy.rl --read-only --mode table "MATCH (o:Item) RETURN o.label, o.color, o.status"
```

With an OpenAI key in `.env` the Q&A works too: `puppy-mind ask "what changed since the first observation?"`.

## Checklist

- [x] Eligibility confirmed with the organizers (user's statement, 2026-12-04)
- [ ] GitHub topic `relate` added; repo still public
- [x] Sample `.rl` store committed (`sample/puppy.rl`)
- [ ] Run `eval/bench_memory.py` on the Pi (and `--neo4j` when Aura is reachable); put the real numbers in the description
- [ ] 2-minute video recorded, no third-party music without permission
- [ ] README links this integration (done) and names provider/model for judges' keys
- [ ] Submitted on Devpost before Dec 11, 6:00 pm PST
