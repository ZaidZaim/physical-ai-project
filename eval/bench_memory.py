"""How fast is the robot's memory? Embedded Relate (a file next to the app) against Neo4j over the network.

    python eval/bench_memory.py                       # Relate only: seeds a temporary store, writes and reads
    python eval/bench_memory.py --neo4j               # also times the READ tools against the Neo4j/Aura in .env / the environment
    python eval/bench_memory.py --store ./puppy.rl    # keep the Relate store (to inspect it with `relate`)

The Neo4j run is READ-ONLY on purpose: it never writes to your database. The read tools are the same Cypher on both engines
(`Memory` and `RelateMemory` share every query), so the difference is where the query runs, not what it asks. Writes (ingest) are timed
on Relate only; on Neo4j each frame is ~10 round trips, so multiply the ping.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("PUPPY_NO_DOTENV", "1")  # bench the code, not one laptop's booth settings

from puppy_mind.config import Settings  # noqa: E402
from puppy_mind.scenario import _scene  # noqa: E402


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def timed(fn, n: int) -> list[float]:
    out = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t) * 1000)
    return out


def reads(m) -> dict:
    lap = (m.find_object("laptop") or [{"id": ""}])[0]["id"]
    return {
        "ping (RETURN 1)": lambda: m._read("RETURN 1 AS x"),
        "find_object('laptop')": lambda: m.find_object("laptop"),
        "related_objects('table')": lambda: m.related_objects("table"),
        "current_view": lambda: m.current_view("Booth"),
        "changes_since (what changed?)": lambda: m.changes_since(None, "Booth"),
        "object_history": lambda: m.object_history(lap),
        "location_summary": lambda: m.location_summary("Booth"),
        "graph_snapshot (UI)": lambda: m.graph_snapshot(),
    }


def table(title: str, rows: dict[str, list[float]]) -> None:
    print(f"\n{title}")
    print(f"  {'':34} {'p50 ms':>9} {'p95 ms':>9} {'max ms':>9}")
    for k, v in rows.items():
        print(f"  {k:34} {statistics.median(v):9.2f} {pct(v, 95):9.2f} {max(v):9.2f}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--neo4j", action="store_true", help="also time the read tools on Neo4j/Aura (read-only)")
    ap.add_argument("--store", help="Relate store to create and keep (default: a temporary file)")
    ap.add_argument("--frames", type=int, default=60, help="frames to ingest on Relate")
    ap.add_argument("--reads", type=int, default=100)
    a = ap.parse_args()

    from puppy_mind.relate_store import RelateMemory

    scenario = json.loads(Path(__file__).with_name("scenarios").joinpath("booth.json").read_text(encoding="utf-8"))
    steps = scenario["steps"]
    tmp = None if a.store else tempfile.TemporaryDirectory()
    path = a.store or str(Path(tmp.name) / "bench.rl")
    result: dict = {"relate_store": path}
    m = RelateMemory(Settings(), path)
    m.init_schema()
    try:
        ing = []
        for i in range(a.frames):
            sc = _scene(steps[i % len(steps)])
            t = time.perf_counter()
            m.ingest(sc, session_id="bench", location=scenario.get("location", "Booth"))
            ing.append((time.perf_counter() - t) * 1000)
        table(f"Relate (embedded, {path}): ingest one camera frame, {a.frames} frames", {"ingest (matching + ~10 writes)": ing})
        rel = {k: timed(fn, a.reads) for k, fn in reads(m).items()}
        table(f"Relate (embedded): read tools, {a.reads} calls each", rel)
        result["relate"] = {"ingest_ms": {"p50": statistics.median(ing), "p95": pct(ing, 95)},
                            "reads_ms": {k: {"p50": statistics.median(v), "p95": pct(v, 95)} for k, v in rel.items()}}
    finally:
        m.close()
    size = Path(path).stat().st_size if Path(path).is_file() else sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
    print(f"\nstore size after {a.frames} frames: {size / 1024:.0f} KiB")
    result["store_kib"] = round(size / 1024)

    if a.neo4j:
        from puppy_mind.config import get_settings
        from puppy_mind.graph import Memory

        s = get_settings()
        if not (s.neo4j_uri and s.neo4j_password):
            print("\n--neo4j: NEO4J_URI / NEO4J_PASSWORD are not set", file=sys.stderr)
            return 2
        n = Memory(s)
        try:
            try:
                n._read("RETURN 1")  # connection + auth are not part of what is timed
            except Exception as e:  # noqa: BLE001 - a paused Aura or no network must not lose the Relate numbers above
                print(f"\n--neo4j: Neo4j is not reachable ({type(e).__name__}); the Relate numbers above stand alone.", file=sys.stderr)
                print("\n" + json.dumps(result, default=str))
                return 0
            neo = {k: timed(fn, min(a.reads, 20)) for k, fn in reads(n).items()}
            table("Neo4j (over the network, read-only): same read tools, 20 calls each", neo)
            result["neo4j"] = {"reads_ms": {k: {"p50": statistics.median(v), "p95": pct(v, 95)} for k, v in neo.items()}}
            print("\nspeed-up (Neo4j p50 / Relate p50):")
            for k in rel:
                print(f"  {k:34} {statistics.median(neo[k]) / max(statistics.median(rel[k]), 1e-9):8.0f}x")
        finally:
            n.close()
    print("\n" + json.dumps(result, default=str))
    if tmp:
        tmp.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
