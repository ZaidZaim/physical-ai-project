"""Embedded Relate (https://relatedb.ai) as the robot's memory: the same world model as graph.py, in-process, in one file on the Pi.

`Memory` (graph.py) talks to Neo4j over Bolt through two methods, `_read` and `_write`. `RelateMemory` keeps every query, the
ingestion logic and the read tools, and only swaps those two methods for an embedded Relate connection. There is no server, no network
hop and no signup: the store is a single `.rl` file (or a directory, or ':memory:' for tests).

Relate's Python connection belongs to the thread that opened it, and this app writes from background threads (NAMS mirroring, the
Q&A agent), so the connection lives on ONE worker thread and every query is handed to it. Queries are serialised, which is what a
single embedded writer does anyway.
"""
from __future__ import annotations

import queue
import threading
from typing import Any

from .config import Settings
from .booth_graph import BOOTH_CONSTRAINTS
from .graph import Memory

_STOP = object()


def _plain(v: Any) -> Any:
    """Relate returns temporals as Temporal(kind, text); the rest of the app expects ISO strings (what neo4j's .data() gives for toString)."""
    if hasattr(v, "kind") and hasattr(v, "text") and type(v).__name__ == "Temporal":
        return v.text
    if isinstance(v, list):
        return [_plain(x) for x in v]
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    return v


class _Worker:
    """Owns the Relate connection on a single thread."""

    def __init__(self, path: str, read_only: bool):
        import relate  # imported here so the rest of the app works without the optional dependency

        self._q: queue.Queue = queue.Queue()
        self._ready = threading.Event()
        self._err: BaseException | None = None
        self._t = threading.Thread(target=self._run, args=(relate, path, read_only), name="relate-store", daemon=True)
        self._t.start()
        self._ready.wait()
        if self._err:
            raise self._err

    def _run(self, relate, path: str, read_only: bool) -> None:
        try:
            conn = relate.connect(path, read_only=True) if read_only else relate.connect(path)
        except BaseException as e:  # noqa: BLE001 - handed to the caller
            self._err = e
            self._ready.set()
            return
        self._ready.set()
        while True:
            item = self._q.get()
            if item is _STOP:
                try:
                    conn.close()
                finally:
                    return
            job, box, done = item
            try:
                if isinstance(job, list):  # several statements, one transaction
                    conn.autocommit = False
                    try:
                        for q, params in job:
                            conn.execute(q, params or {}).consume()
                        conn.commit()
                    except BaseException:
                        conn.rollback()
                        raise
                    finally:
                        conn.autocommit = True
                    box.append([])
                else:
                    q, params = job
                    cur = conn.execute(q, params or {})
                    box.append([{k: _plain(v) for k, v in dict(r).items()} for r in cur])
            except BaseException as e:  # noqa: BLE001
                box.append(e)
            done.set()

    def _submit(self, job) -> list[dict[str, Any]]:
        box: list = []
        done = threading.Event()
        self._q.put((job, box, done))
        done.wait()
        if isinstance(box[0], BaseException):
            raise box[0]
        return box[0]

    def run(self, q: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        return self._submit((q, params))

    def run_tx(self, steps: list[tuple[str, dict[str, Any]]]) -> None:
        self._submit(list(steps))

    def close(self) -> None:
        self._q.put(_STOP)
        self._t.join(timeout=5)


class RelateMemory(Memory):
    """`Memory` on an embedded Relate store. `path`: a `.rl` file, a directory, or ':memory:'."""

    def __init__(self, s: Settings, path: str | None = None, *, read_only: bool = False):
        self.s = s
        self.db = "relate"
        self.path = path or s.relate_path or ":memory:"
        self._w = _Worker(self.path, read_only)

    def close(self) -> None:
        self._w.close()

    def _read(self, q: str, **p) -> list[dict[str, Any]]:
        return self._w.run(q, p)

    def _write(self, q: str, **p) -> list[dict[str, Any]]:
        return self._w.run(q, p)

    def _write_tx(self, steps: list[tuple[str, dict[str, Any]]]) -> None:
        self._w.run_tx(steps)

    def init_schema(self) -> None:
        """Constraints and indexes, best effort: Relate supports a subset, and a missing one only costs speed or a safety net.
        The one-time Aura migrations (_migrate_*) are skipped: a Relate store is created by this version of the app."""
        self.skipped_schema: list[str] = []
        self.init_booth_schema()
        for q in [
            "CREATE CONSTRAINT item_item_id IF NOT EXISTS FOR (n:Item) REQUIRE n.itemId IS UNIQUE",
            "CREATE CONSTRAINT sighting_id IF NOT EXISTS FOR (n:Sighting) REQUIRE n.id IS UNIQUE",
            "CREATE CONSTRAINT session_id IF NOT EXISTS FOR (n:Session) REQUIRE n.id IS UNIQUE",
            "CREATE CONSTRAINT place_name IF NOT EXISTS FOR (n:Place) REQUIRE n.name IS UNIQUE",
            "CREATE CONSTRAINT robot_name IF NOT EXISTS FOR (n:Robot) REQUIRE n.name IS UNIQUE",
            "CREATE CONSTRAINT place_place_id IF NOT EXISTS FOR (n:Place) REQUIRE n.placeId IS UNIQUE",
            "CREATE CONSTRAINT dialogue_id IF NOT EXISTS FOR (n:Dialogue) REQUIRE n.id IS UNIQUE",
            "CREATE CONSTRAINT utterance_id IF NOT EXISTS FOR (n:Utterance) REQUIRE n.id IS UNIQUE",
            "CREATE CONSTRAINT reasoning_step_id IF NOT EXISTS FOR (n:ReasoningStep) REQUIRE n.id IS UNIQUE",
            "CREATE CONSTRAINT lookup_id IF NOT EXISTS FOR (n:Lookup) REQUIRE n.id IS UNIQUE",
            "CREATE INDEX item_label IF NOT EXISTS FOR (n:Item) ON (n.label)",
            "CREATE INDEX sighting_ts IF NOT EXISTS FOR (n:Sighting) ON (n.ts)",
            "CREATE INDEX item_status IF NOT EXISTS FOR (n:Item) ON (n.status)",
        ]:
            try:
                self._write(q)
            except Exception as e:  # noqa: BLE001
                self.skipped_schema.append(f"{q.split(' IF ')[0]}: {str(e)[:120]}")
        self._write("MERGE (:Robot {name:$n})", n=self.s.robot_name)

    def init_booth_schema(self) -> None:
        for q in BOOTH_CONSTRAINTS:
            try:
                self._write(q)
            except Exception as e:  # noqa: BLE001 - BoothGraph only tolerates neo4j's ClientError
                self.skipped_schema.append(f"{q.split(' IF ')[0]}: {str(e)[:120]}")
