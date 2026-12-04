"""The robot's memory on embedded Relate (relate_store.py): the same Memory API as Neo4j, in-process and in one file."""
import pytest

pytest.importorskip("relate")

from puppy_mind.config import Settings
from puppy_mind.models import Detection, Relation, Scene
from puppy_mind.relate_store import RelateMemory


def scene(objs, rels=(), room="office"):
    return Scene(
        summary="a desk", room_type=room, room_confidence=0.9,
        objects=[Detection(idx=i, label=l, color=c, description="", zone=z, confidence=0.9) for i, (l, c, z) in enumerate(objs)],
        relations=[Relation(subject=a, predicate=p, object=b, confidence=0.9) for a, p, b in rels],
    )


FULL = [("laptop", "silver", "center"), ("table", "brown", "center"), ("mug", "red", "left")]
NO_LAPTOP = [("table", "brown", "center"), ("mug", "red", "left")]


@pytest.fixture
def mem():
    m = RelateMemory(Settings(), ":memory:")
    m.init_schema()
    yield m
    m.close()


def fill(m, sid="s1"):
    for i in range(2):
        m.ingest(scene(FULL, [(0, "ON", 1), (2, "NEXT_TO", 0)]), session_id=sid, location="Office")
    for i in range(3):  # the laptop is not seen three times in a row: possibly gone
        m.ingest(scene(NO_LAPTOP), session_id=sid, location="Office")


def test_schema_is_enforced_not_skipped(mem):
    assert mem.skipped_schema == []


def test_ingest_tracks_presence_relations_and_absence(mem):
    fill(mem)
    laptop = mem.find_object("laptop")[0]
    assert laptop["status"] == "possibly_gone" and laptop["consecutive_misses"] == 3
    assert laptop["location"] == "Office" and laptop["times_seen"] == 2
    on = [r for r in mem.related_objects("table", "ON", include_ended=True) if r["label"] == "laptop"][0]
    assert on["currently"] is False and on["ended_by"] == "possibly_gone"
    assert mem.find_object("red mug")[0]["label"] == "mug"


def test_temporal_questions(mem):
    fill(mem)
    ch = mem.changes_since()
    assert any("POSSIBLY GONE" in l and "laptop" in l for l in ch["summary"])
    assert any("RELATION ENDED" in l for l in ch["summary"])
    assert mem.first_observation()["objects"] and mem.current_view()["observation"]
    summary = mem.location_summary("Office")
    assert summary["observations"]["observations"] == 5 and len(summary["objects"]) == 3
    assert len(mem.timeline(3)) == 3
    hist = mem.object_history(mem.find_object("mug")[0]["id"])
    assert len(hist["object"]["sightings"]) == 5 and hist["relations"]


def test_timestamps_come_back_as_strings(mem):
    fill(mem)
    assert isinstance(mem.timeline(1)[0]["ts"], str)
    assert isinstance(mem.current_view()["ts"], str)


def test_places_ids_are_unique_even_created_in_the_same_second(mem):
    ids = {mem.ensure_place(f"Room {i}") for i in range(20)}
    assert len(ids) == 20  # Relate's randomUUID() is time-ordered: a head-of-uuid id collided


def test_places_adjacency_routes_and_merges(mem):
    fill(mem)
    for n in ("Hall", "Kitchen"):
        mem.ensure_place(n, "hallway")
    mem.note_transition("Office", "Hall")
    mem.note_transition("Hall", "Kitchen")
    assert mem.route_between("Office", "Kitchen") == ["Office", "Hall", "Kitchen"]
    assert mem.route_between("Office", "Nowhere") is None
    mem.touch_place("Office", "office")
    mem.set_robot_place("Office", 12.0)
    mem.set_robot_place("Hall", 3.0)
    assert mem.read_cypher("MATCH (:Robot)-[c:CURRENTLY_IN]->(p:Place) RETURN p.name AS p") == [{"p": "Hall"}]
    ov = {p["name"]: p for p in mem.places_overview()}
    assert ov["Office"]["objects"] == 3 and ov["Office"]["sightings"] == 5
    assert {a["place"] for a in ov["Hall"]["adjacent"]} == {"Office", "Kitchen"}
    assert mem.merge_places("Kitchen", "Hall") is True
    assert "Kitchen" not in {p["name"] for p in mem.list_places()}


def test_split_and_duplicate_merge(mem):
    fill(mem)
    ids = mem.object_ids_at("Office")
    assert len(ids) == 3
    moved = mem.split_place("Office", "Annex", [mem.find_object("mug")[0]["id"]], "office")
    assert moved == 1 and len(mem.object_ids_at("Annex")) == 1
    # two red mugs in one place that were never in the same frame are one mug seen from two angles: merged, history kept
    mem._write("MATCH (p:Place {name:'Annex'}) CREATE (:Item {itemId:'obj-dup', label:'mug', color:'red', status:'present', seenCount:1, missCount:0})"
               "-[:LOCATED_AT {count:1}]->(p)")
    pairs = mem.consolidate_duplicates("Annex", dry_run=True)
    assert len(pairs) == 1 and {pairs[0]["keep"], pairs[0]["drop"]} >= {"obj-dup"}
    assert len(mem.consolidate_duplicates("Annex")) == 1
    assert mem.object_ids_at("Annex") == [mem.find_object("mug")[0]["id"]]


def test_conversation_and_reasoning_memory_is_one_transaction(mem):
    fill(mem)
    mug = mem.find_object("mug")[0]["id"]
    sid = mem.record_exchange("s1", "where is my mug?", "On the table.", [{"tool": "find_object", "args": {"label": "mug"}, "result": []}], [mug])
    mem.record_exchange("s1", "and the laptop?", "Possibly gone.", [], [])
    assert sid.startswith("step-")
    counts = mem.label_counts()
    assert counts["Dialogue"] == 1 and counts["Utterance"] == 4 and counts["ReasoningStep"] == 2 and counts["Lookup"] == 1
    follow = mem.read_cypher("MATCH (:Utterance)-[f:FOLLOWED_BY]->(:Utterance) RETURN count(f) AS n")
    assert follow == [{"n": 3}]  # q->a, a->q2, q2->a2


def test_failed_transaction_rolls_back(mem):
    with pytest.raises(Exception):
        mem._write_tx([("CREATE (:Dialogue {id:'x'})", {}), ("THIS IS NOT CYPHER", {})])
    assert mem.read_cypher("MATCH (d:Dialogue) RETURN count(d) AS n") == [{"n": 0}]


def test_graph_views_and_stats(mem):
    fill(mem)
    mem.record_exchange("s1", "q", "a", [{"tool": "t", "args": {}, "result": 1}], [])
    for lens in ("long", "short", "reasoning", "all"):
        g = mem.graph_snapshot(lens=lens)
        assert g["nodes"], lens
    assert mem.stats()["possibly_gone"] == 1
    assert mem.memory_summary()
    assert mem.rel_counts()


def test_booth_conversations(mem):
    mem.ensure_place("Booth")
    mem.save_conversation({"id": "c1", "topics": ["graphs", "robots"], "enjoyed": ["robots"], "questions": ["what is a graph?"], "turns": 3},
                          place="Booth", ts="2026-11-28T10:00:00+00:00")
    mem.save_conversation({"id": "c1", "topics": ["graphs"], "turns": 4}, place="Booth", ts="2026-11-28T10:00:00+00:00")
    got = mem.list_conversations()
    assert len(got) == 1 and got[0]["turns"] == 4
    assert mem.booth_insights()
    assert mem.delete_conversation("c1") is True and mem.list_conversations() == []


def test_read_cypher_refuses_writes(mem):
    assert "error" in mem.read_cypher("MATCH (n) DETACH DELETE n")[0]


def test_reset_only_clears_the_apps_labels(mem):
    fill(mem)
    mem.reset()
    assert mem.read_cypher("MATCH (n) RETURN count(n) AS n") == [{"n": 0}]


def test_store_is_one_file_and_survives_a_restart(tmp_path):
    path = str(tmp_path / "puppy.rl")
    m = RelateMemory(Settings(), path)
    m.init_schema()
    fill(m)
    m.close()
    again = RelateMemory(Settings(), path)
    try:
        assert again.find_object("laptop")[0]["status"] == "possibly_gone"
        assert again.timeline(10)
    finally:
        again.close()
    assert (tmp_path / "puppy.rl").exists()


def test_seed_and_verify_scripts_run_on_a_relate_file(tmp_path):
    """The repo's own end-to-end check (eval/verify_graph.py, written for Aura) passes on a Relate file seeded through the real CLI."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    # not what other tests leak into os.environ (test_brain_places sets PUPPY_FAKE_MEMORY for good), and never this laptop's Aura
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PUPPY_", "NEO4J_", "PERCEPTION", "NAMS_"))}
    env.update(PUPPY_NO_DOTENV="1", RELATE_PATH=str(tmp_path / "puppy.rl"))
    seed = subprocess.run([sys.executable, "-m", "puppy_mind.cli", "seed", "--yes", "eval/scenarios/booth.json"],
                          cwd=root, env=env, capture_output=True, text=True, timeout=120)
    assert seed.returncode == 0, seed.stderr
    check = subprocess.run([sys.executable, "eval/verify_graph.py"], cwd=root, env=env, capture_output=True, text=True, timeout=120)
    assert "ALL PASS" in check.stdout, check.stdout + check.stderr
