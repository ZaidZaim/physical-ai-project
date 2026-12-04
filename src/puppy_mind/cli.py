"""puppy-mind CLI.  `puppy-mind --help`"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .brain import Brain
from .config import get_settings


def _p(x) -> None:
    print(json.dumps(x, indent=2, default=str, ensure_ascii=False))


def _nams_cmd(args, s) -> int:
    """nams-check / nams-setup / nams-sync. Talks to NAMS (and Aura for sync); never needs the robot."""
    from pathlib import Path

    from .nams import Nams

    if not s.nams_api_key:
        print("NAMS_API_KEY is not set in .env")
        return 2
    n = Nams(s)
    try:
        if args.cmd == "nams-check":
            for title, path in (("status", "/v1/status"), ("workspace", "/v1/workspace"),
                                ("active ontology", "/v1/ontologies/active"), ("entity count", "/v1/entities/count")):
                r = n._req("GET", path)
                if r is None and n.auth == "invalid":
                    print(f"{title}: REJECTED - {n.stats['last_error']}")
                    return 1
                text = json.dumps(r, default=str, ensure_ascii=True)  # emoji in ontology icons break cp1252 consoles
                print(f"{title}: {text[:600] + (' ...' if len(text) > 600 else '') if r is not None else 'unavailable (' + n.stats['last_error'] + ')'}")
            print(f"\nworkspace header: {s.nams_workspace_id or '(none)'}   base: {s.nams_base_url}")
            return 0
        if args.cmd == "nams-setup":
            spec = json.loads(Path("ontology/puppy_pi.json").read_text(encoding="utf-8"))
            for obj in s.vocab:  # let NAMS extraction map common nouns in observation text to PhysicalObject
                spec["ontology"]["extraction_aliases"].setdefault(obj, "Object")
            if args.preview:  # what NAMS would extract from this text with the file's ontology: nothing is stored or changed
                n.http.timeout = 120  # extraction with a draft ontology took over 20 s
                r = n._req("POST", "/v1/ontologies/preview", {"text": args.preview, "ontology": spec["ontology"]})
                if r is None:
                    print("preview failed:", n.stats["last_error"])
                    return 1
                for e in r.get("entities", []):
                    print(f"  {e.get('type')}: {e.get('name')}  ({e.get('decision')})")
                for x in r.get("relationships", []):
                    print(f"  {x.get('source')} -[{x.get('type')}]-> {x.get('target')}")
                return 0
            # a new revision of the existing puppy-pi ontology (PUT), so its history stays in one place; created only the first time
            mine = [o for o in (n._req("GET", "/v1/ontologies") or {}).get("ontologies", [])
                    if o.get("name") == spec["ontology"]["domain"]["id"] and not o.get("is_system")]
            versions = ((n._req("GET", f"/v1/ontologies/{mine[0]['id']}") or {}).get("versions") or []) if mine else []
            newest = max(versions, key=lambda v: v.get("revision") or 0, default={})
            if newest.get("message") == spec["message"]:  # this file is already the newest revision: no identical copy
                r = newest
            else:
                r = n._req("PUT", f"/v1/ontologies/{mine[0]['id']}", spec) if mine else n._req("POST", "/v1/ontologies", spec)
            if r is None:
                print("create failed:", n.stats["last_error"])
                if "403" in n.stats["last_error"]:
                    print("This API key can read and write memory but is not allowed to manage ontologies.")
                    print("Memory sync works without it: the app already uses the types of your active ontology (Agent, Location, Object, Person).")
                    print("The booth types (Organization, Topic, Event) reach NAMS once this version is created and activated.")
                return 1
            r = r.get("version") or r
            print("created ontology version:", json.dumps({k: r.get(k) for k in ("id", "ontology_id", "revision", "semver_tag", "validation_mode")}))
            if args.activate:
                a = n._req("POST", "/v1/ontologies/active", {"version_id": r["id"]})
                print("activated" if a is not None else "activation failed: " + n.stats["last_error"])
                return 0 if a is not None else 1
            print("NOT activated (this changes how your workspace extracts entities). Re-run with --activate to switch to it.")
            return 0
        if args.cmd == "nams-sync":
            from .graph import open_memory

            mem = open_memory(s)
            n.mem = mem
            if args.booth:  # the anonymous booth conversations only (the world model is untouched)
                print("booth:", n.sync_conversations(mem.list_conversations(), s.robot_name))
                n.flush(60)
                print("done:", n.status())
                mem.close()
                return 0 if n.auth != "invalid" else 1
            if args.rebuild:
                links = mem.nams_links()
                gone = 0
                for v in links.values():  # only entities THIS app created: the ones our objects point to
                    if n._req("DELETE", f"/v1/entities/{v['id']}") is not None:
                        gone += 1
                names = {s.robot_name: "Agent"}
                for loc, pid in {(o["location"], o.get("place_id")) for o in mem.export_for_nams(args.location)["objects"]}:
                    names[n._place_name(loc, pid)] = "Location"  # the same name live syncing uses ("Hallway af09af")
                for nm, typ in names.items():  # our fixed entities, recognised by our own description text
                    for e in (n._req("GET", "/v1/entities/by-name", params={"name": nm, "type": typ}) or {}).get("entities", []):
                        if (e.get("description") or "").startswith(("Place observed by", "Hiwonder PuppyPi")):
                            if n._req("DELETE", f"/v1/entities/{e['id']}") is not None:
                                gone += 1
                print(f"rebuild: deleted {gone} NAMS entities created by this app; cleared {mem.clear_nams_links()} links in Aura")
                n._links.clear()
            n._load_links()
            snap = mem.export_for_nams(args.location)
            by_loc: dict[str, list] = {}
            for o in snap["objects"]:
                by_loc.setdefault(o["location"], []).append(o)
            for loc, objs in by_loc.items():
                ids = {o["id"] for o in objs}
                rels = [r for r in snap["relations"] if r["a"] in ids and r["b"] in ids]
                print(loc, n.sync_snapshot(objs, rels, loc, s.robot_name, place_id=objs[0].get("place_id")))
            n.flush(60)
            print("done:", n.status())
            mem.close()
            return 0 if n.auth != "invalid" else 1
    finally:
        n.close()
    return 1


def _aura_reachable(s) -> str:
    """'' if the Aura login works, otherwise a short reason. Never raises. An embedded Relate store has nothing to reach."""
    if s.relate_path:
        return ""
    if not (s.neo4j_uri and s.neo4j_password):
        return "NEO4J_URI / NEO4J_PASSWORD are not set in .env"
    try:
        from neo4j import GraphDatabase

        d = GraphDatabase.driver(s.neo4j_uri, auth=(s.neo4j_user, s.neo4j_password),
                                 connection_timeout=8, max_transaction_retry_time=2)
        try:
            d.verify_connectivity()
        finally:
            d.close()
        return ""
    except Exception as e:
        return f"{type(e).__name__}: {str(e)[:120]}"


def _robot_test(robot_ip: str, port: int, light: bool = True, combine: bool = False,
                real_memory: bool = False) -> int:
    import os
    import socket
    import threading
    import webbrowser

    import uvicorn

    from .robotcheck import _open, camera_url, check, find_robot, local_ips, pi_like_hosts, local_prefix

    ips = local_ips()
    if robot_ip == "auto":
        if any(i.startswith("192.168.149.") for i in ips):
            robot_ip = "192.168.149.1"  # on the robot's own hotspot
            print("Laptop is on the robot's own hotspot.")
        else:
            pre = local_prefix()
            print(f"Looking for the PuppyPi on your network ({pre}.x) ...")
            found = find_robot() if pre else []
            if len(found) == 1:
                robot_ip = found[0]
                print(f"Found it: {robot_ip}\n")
            elif len(found) > 1:
                print("Several robots/cameras answered: " + ", ".join(found))
                print("Re-run with --robot-ip <one of them>.")
                return 1
            else:
                print("\nNo PuppyPi found on this network.")
                pis = pi_like_hosts(pre) if pre else []
                if pis:
                    print("Devices here with a Raspberry Pi network chip (one may be the robot, e.g. with its camera/ROS services stopped):")
                    for ip, mac in pis:
                        print(f"   {ip}  {mac}")
                    print("Try: uv run puppy-mind robot-check <that ip>")
                else:
                    print("None of the devices here look like a Raspberry Pi, so the robot has not joined this Wi-Fi.")
                print("""
Put the robot on your home Wi-Fi ("LAN mode"). Easiest: WonderPi phone app -> choose PuppyPi -> "+" -> LAN Mode ->
home Wi-Fi password -> "Connect to Device Hotspot" (join HW..., password hiwonder) -> return. Success: robot icon in the app
and the expansion-board LED stays on. Hold the robot icon in the app to read its IP, then:
    uv run puppy-mind robot-test --robot-ip <that ip>
Or join the robot's own hotspot (HW...) and run this command again.""")
                return 1
    else:
        try:  # allow a hostname such as raspberrypi.fritz.box
            robot_ip = socket.gethostbyname(robot_ip)
        except OSError:
            print(f"Cannot resolve {robot_ip}")
            return 1

    prefix = robot_ip.rsplit(".", 1)[0] + "."
    mine = [i for i in ips if i.startswith(prefix)]
    if not mine:
        print(f"Note: this laptop has no address on {prefix}x (laptop: {', '.join(i for i in ips if not i.startswith(('172.', '169.254.'))) or 'unknown'}).")
        print("The robot is on a different network segment (guest Wi-Fi, repeater or other Wi-Fi?). Trying anyway.")
        laptop = next((i for i in ips if i.startswith(("192.168.", "10."))), "<laptop-ip>")
    else:
        laptop = mine[0]
    print(f"Robot: {robot_ip}   Laptop: {laptop}\n")

    code = check(robot_ip)
    cam = camera_url(robot_ip, light=light) if code == 0 else None
    if not cam:  # the robot is still off or booting: its camera comes up with it at the usual address
        cam = f"http://{robot_ip}:8080/stream?topic=/usb_cam/image_raw" + ("&width=320&height=240&quality=50" if light else "")
    if combine:
        os.environ["DRIVE_COMBINE"] = "1"

    from .config import get_settings

    s = get_settings()
    if real_memory:
        why = _aura_reachable(s)
        if why:
            print(f"\nAura is NOT reachable ({why}). Using in-RAM memory for now: nothing will be saved.")
            os.environ["PUPPY_FAKE_MEMORY"] = "1"
        else:
            print(f"\nEmbedded Relate store ({s.relate_path}): observations will be saved to this file." if s.relate_path
                  else f"\nAura connected ({s.neo4j_uri}): observations will be saved to your graph.")
            if not s.openai_api_key:
                print("OPENAI_API_KEY is not set: camera frames will NOT be analysed yet (video and driving still work).")
    else:
        os.environ["PUPPY_FAKE_MEMORY"] = "1"
    if not real_memory or os.environ.get("PUPPY_FAKE_MEMORY") == "1":
        os.environ["PERCEPTION"] = "off"  # driving test only: camera frames are NOT sent to OpenAI
        print("Frame analysis is OFF (frames stay on this computer). Use --real-memory with Aura reachable to turn it on.")
    elif s.openai_api_key:
        print(f"Frame analysis is ON: about one camera frame every {s.watch_interval_s:g}s is sent to OpenAI ({s.vision_model}) while the camera runs.")
    bridge = _open(robot_ip, 9090, 2.0)
    # Always: the app keeps retrying until the robot answers. Seen at the booth: the robot was rebooting when the app started, and
    # tricks, driving and the camera stayed off until the app was restarted.
    os.environ["ROSBRIDGE_URL"] = f"ws://{robot_ip}:9090"
    if not bridge:
        print(f"\n The robot's rosbridge (ws://{robot_ip}:9090) does not answer yet: the app keeps trying, so a booting robot is fine.")
    os.environ["CAMERA_SOURCE"] = cam or ""  # never fall back to a laptop webcam while testing the robot
    base = f"http://{laptop}:{port}"
    if bridge:
        print(f"""
 DRIVING: the robot's rosbridge is reachable (ws://{robot_ip}:9090), so NOTHING needs to run on the robot.
 In the page: [Start camera], [Enable keyboard drive], then W/S forward-back, A/D turn, Space=stop, 1/2/3=speed.
 Start on speed 1 with the dog held off the ground. Keep a hand on it / the power switch: if this laptop
 crashes or Wi-Fi drops mid-walk the robot is NOT told to stop (the dead-man runs on the laptop).
 Camera: {cam or 'NOT FOUND'}
""")
    else:
        print(f"""
 Driving, tricks and the camera start as soon as the robot is up (if its rosbridge never comes up, run puppy_drive.py
 on the robot instead: docs/ROBOT_SETUP.md section 4a, {base}/robot/puppy_drive.py).
 Camera: {cam}
""")
    threading.Timer(2.5, lambda: webbrowser.open(f"http://localhost:{port}")).start()
    uvicorn.run("puppy_mind.server:app", host="0.0.0.0", port=port)
    return 0


class _Tee:
    """Everything printed goes to the window and to the booth log (the window keeps only its last lines)."""

    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, s):
        try:
            self.stream.write(s)
        except UnicodeEncodeError:  # a console that cannot show a character: the log still gets it
            self.stream.write(s.encode("ascii", "replace").decode())
        self.log.write(s)
        self.log.flush()
        return len(s)

    def flush(self):
        self.stream.flush()
        self.log.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


def _booth(robot_ip: str, port: int, log_path: str | None) -> int:
    """Start the booth: the robot app with Aura memory, and a log of everything it prints (logs/booth-<date>.log)."""
    import datetime
    import sys
    from pathlib import Path

    path = Path(log_path) if log_path else Path("logs") / f"booth-{datetime.date.today().isoformat()}.log"
    path.parent.mkdir(parents=True, exist_ok=True)
    log = open(path, "a", encoding="utf-8", buffering=1)
    log.write(f"\n===== booth started {datetime.datetime.now().isoformat(timespec='seconds')} =====\n")
    sys.stdout, sys.stderr = _Tee(sys.stdout, log), _Tee(sys.stderr, log)
    print(f"Booth log: {path.resolve()} (what visitors said is in it: delete it after the booth day)")
    return _robot_test(robot_ip, port, light=True, real_memory=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="puppy-mind")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init", help="create constraints/indexes in Aura and verify connectivity")
    o = sub.add_parser("observe", help="describe one image file and write it to memory")
    o.add_argument("image")
    o.add_argument("--location")
    w = sub.add_parser("watch", help="continuously observe CAMERA_SOURCE")
    w.add_argument("--source")
    w.add_argument("--interval", type=float)
    a = sub.add_parser("ask", help="ask a question (omit for interactive chat)")
    a.add_argument("question", nargs="?")
    a.add_argument("--evidence", action="store_true")
    sd = sub.add_parser("seed", help="replay a scripted scenario (no camera/OpenAI needed)")
    sd.add_argument("scenario", nargs="?", default="eval/scenarios/booth.json")
    sd.add_argument("--yes", action="store_true", help="confirm writing FAKE scripted data into the configured Aura database")
    sd.add_argument("--nams", action="store_true", help="also write the scripted data to NAMS (off by default: it is fake test data)")
    sub.add_parser("stats")
    pd = sub.add_parser("purge-demo", help="remove ONLY scripted/demo data (sources scenario/demo) from Aura; real observations are kept")
    pd.add_argument("--yes", action="store_true", help="actually delete (default is a dry run)")
    sp = sub.add_parser("split-place", help="split a place that mixed several rooms into groups by time (dry run unless --yes)")
    sp.add_argument("place")
    sp.add_argument("--gap", type=float, default=90.0, help="seconds between objects' last_seen that start a new group")
    sp.add_argument("--yes", action="store_true", help="apply: the first group stays, the others become 'PLACE 2', 'PLACE 3', ...")
    cd = sub.add_parser("consolidate", help="merge duplicate objects (same label, never in one frame together); dry run unless --yes")
    cd.add_argument("--place")
    cd.add_argument("--loose", action="store_true", help="also merge when one colour is unknown")
    cd.add_argument("--yes", action="store_true")
    rs = sub.add_parser("reset-spatial", help="delete ALL places, objects and camera sightings (clean start); dialogue is kept; dry run unless --yes")
    rs.add_argument("--yes", action="store_true")
    ic = sub.add_parser("imu-check", help="turn the robot left for ~2 s and report whether the heading went UP (needs the robot on and rosbridge)")
    ic.add_argument("--robot-ip", required=True)
    sub.add_parser("reset").add_argument("--yes", action="store_true")
    e = sub.add_parser("eval", help="run the question set against current memory")
    e.add_argument("questions", nargs="?", default="eval/questions.json")
    e.add_argument("--nams", action="store_true", help="also record the eval Q&A in NAMS (off by default)")
    sv = sub.add_parser("serve", help="web UI + robot ingest API")
    sv.add_argument("--host", default="0.0.0.0")
    sv.add_argument("--port", type=int, default=8000)
    sv.add_argument("--robot-test", action="store_true",
                    help="no Aura/OpenAI needed: live camera + keyboard drive only (memory is in-RAM)")
    sv.add_argument("--rosbridge", help="drive via the robot's rosbridge, e.g. ws://192.168.149.1:9090 (no robot terminal needed)")
    sv.add_argument("--camera", help="camera source for the Start camera button (overrides CAMERA_SOURCE)")
    rt = sub.add_parser("robot-test", help="one command: find robot on its hotspot, start server+camera, print robot commands")
    rt.add_argument("--robot-ip", default="auto", help="robot IP or hostname; auto = its hotspot, else scan your home network")
    rt.add_argument("--port", type=int, default=8000)
    rt.add_argument("--full-camera", action="store_true", help="full-size camera stream instead of the lighter 320x240")
    rt.add_argument("--real-memory", action="store_true", help="save observations to Aura (and analyse frames with OpenAI) instead of in-RAM memory")
    rt.add_argument("--combine", action="store_true", help="allow forward+turn together (risky on this robot)")
    bt = sub.add_parser("booth", help="start the booth: the robot app with Aura memory, logged to logs/booth-<date>.log")
    bt.add_argument("--robot-ip", default=os.getenv("ROBOT_IP", "auto"), help="robot IP (default: ROBOT_IP in .env, else search the network)")
    bt.add_argument("--port", type=int, default=8000)
    bt.add_argument("--log", help="log file (default: logs/booth-<date>.log)")
    sub.add_parser("nams-check", help="test the NAMS key/workspace and show the active ontology")
    ns = sub.add_parser("nams-setup", help="create the puppy-pi ontology in NAMS, or its next revision (add --activate to switch to it)")
    ns.add_argument("--activate", action="store_true")
    ns.add_argument("--preview", metavar="TEXT", help="only show what NAMS would extract from TEXT with ontology/puppy_pi.json (changes nothing)")
    nc = sub.add_parser("nams-sync", help="backfill the Aura world model into NAMS entities and relationships")
    nc.add_argument("--location")
    nc.add_argument("--booth", action="store_true", help="copy the anonymous booth conversations saved in Aura to NAMS instead")
    nc.add_argument("--rebuild", action="store_true", help="first delete the NAMS entities this app created (found via the links on our objects), then recreate them")
    et = sub.add_parser("export-tour", help="save the frames stored in Aura as a replayable tour (read-only)")
    et.add_argument("--session", help="only this session (default: all)")
    et.add_argument("--out", help="file to write (default: tours/tour-<time>.jsonl)")
    ry = sub.add_parser("replay-tour", help="replay a tour through room recognition + matching on in-RAM memory (no Aura, no OpenAI)")
    ry.add_argument("tour", help="a .jsonl tour file, or a directory recorded with --record")
    ry.add_argument("-v", "--verbose", action="store_true", help="one line per frame")
    ry.add_argument("--new-frames", type=int, help="override NEW_PLACE_CONFIRM_FRAMES for this replay")
    for p_ in (w, sv, rt):
        p_.add_argument("--record", metavar="DIR", nargs="?", const="", help="record a tour (pictures + detections) for evaluation; default dir tours/tour-<time>")
    rc = sub.add_parser("robot-check", help="probe the PuppyPi at an IP and find the working camera URL")
    rc.add_argument("ip", help="robot IP, or 'auto' to scan the local network")
    args = ap.parse_args(argv)
    if getattr(args, "record", None) is not None:
        from .tour import default_tour_path

        os.environ["RECORD_TOUR"] = args.record or str(default_tour_path())
        print(f"Recording a tour to {os.environ['RECORD_TOUR']} (pictures + detections; keep it out of git)")

    if args.cmd == "booth":
        return _booth(args.robot_ip, args.port, args.log)

    if args.cmd == "robot-test":
        return _robot_test(args.robot_ip, args.port, light=not args.full_camera, combine=args.combine, real_memory=args.real_memory)

    if args.cmd in ("export-tour", "replay-tour"):
        from . import tour

        s = get_settings()
        if args.cmd == "export-tour":
            from .graph import open_memory

            mem = open_memory(s)
            try:
                frames = tour.export(mem, args.session)
            finally:
                mem.close()
            out = tour.save(frames, args.out or f"{tour.default_tour_path()}.jsonl")
            print(f"{len(frames)} frames from {len({f['session'] for f in frames})} sessions -> {out}")
            return 0
        if args.new_frames:
            import dataclasses

            s = dataclasses.replace(s, new_place_confirm_frames=args.new_frames)
        res = tour.replay(tour.load(args.tour), s, verbose=args.verbose)
        print()
        print(f"{res['frames']} frames: {res['filed']} filed under a room (incl. held-back frames filed once a move was confirmed), "
              f"{res['frames'] - res['filed']} dropped")
        print(f"rooms now:      {res['rooms']}")
        print(f"rooms recorded: {res['rooms_recorded']}")
        print(f"same room as recorded: {res['agreement']:.0%}" if res["agreement"] is not None else "no frames filed")
        print("room map learned (neighbours, times):")
        for link, c in res["map"].items():
            print(f"  {link}: {c}x")
        return 0

    if args.cmd == "imu-check":
        import time

        from .drive import DriveState
        from .pose import HeadingTracker, wrap180
        from .rosbridge import RosbridgeDriver

        ds, hd = DriveState(), HeadingTracker()
        rb = RosbridgeDriver(f"ws://{args.robot_ip}:9090", ds, on_imu=hd.feed).start()
        try:
            t0 = time.time()
            while not rb.connected and time.time() - t0 < 8:
                time.sleep(0.2)
            if not rb.connected:
                print("could not reach rosbridge:", rb.error)
                return 1
            time.sleep(1.5)
            at_rest = hd.value()
            if at_rest is None:
                print("connected, but no IMU data arrived: the topic", rb.IMU_TOPIC, "is not publishing")
                return 1
            print(f"IMU ok ({rb.imu_samples} samples). Heading at rest: {at_rest:.1f} deg. Turning LEFT for 2 s, the robot will move...")
            ds.arm(True)
            end = time.time() + 2.0
            while time.time() < end:
                ds.command(0.0, 0.0, 0.6)  # positive yaw = left (counter-clockwise)
                time.sleep(0.1)
            ds.stop()
            time.sleep(1.0)
            ds.arm(False)
            delta = wrap180(hd.value() - at_rest)
            print(f"heading change after a LEFT turn: {delta:+.1f} deg")
            if delta > 10:
                print("PASS: heading rises when the robot turns left, as the spatial code assumes.")
            elif delta < -10:
                print("REVERSED: the heading falls on a left turn. Tell me and I will flip the sign.")
            else:
                print("The robot barely turned (or the gyro barely moved): try again on a hard floor.")
            return 0 if delta > 10 else 2
        finally:
            ds.arm(False)
            rb.close()

    if args.cmd == "robot-check":
        from .robotcheck import check, scan

        return scan(args.ip.split(":", 1)[1] if args.ip.startswith("auto:") else None) if args.ip.startswith("auto") else check(args.ip)

    if args.cmd == "serve":
        import uvicorn

        if args.robot_test:
            os.environ["PUPPY_FAKE_MEMORY"] = "1"
            print("ROBOT TEST MODE: memory is in-RAM and nothing is saved to Aura.")
        if args.camera:
            os.environ["CAMERA_SOURCE"] = args.camera
        if args.rosbridge:
            os.environ["ROSBRIDGE_URL"] = args.rosbridge

        uvicorn.run("puppy_mind.server:app", host=args.host, port=args.port)
        return 0

    s = get_settings()
    if args.cmd.startswith("nams-"):
        return _nams_cmd(args, s)
    need_ai = args.cmd in {"observe", "watch", "ask", "eval"}
    if need_ai and not s.openai_api_key:
        print("OPENAI_API_KEY is not set (put it in .env)", file=sys.stderr)
        return 2
    brain = Brain(s, need_openai=need_ai)
    if args.cmd in ("seed", "eval") and not getattr(args, "nams", False):
        brain.nams.enabled = False  # scripted/test activity must not pollute the real NAMS workspace
    if args.cmd == "eval":
        brain.remember_exchanges = False  # the questions are a test, not a conversation: keep them out of the robot's memory
    try:
        if args.cmd == "init":
            brain.mem.init_schema()
            _p({"connected": True, "database": f"relate:{s.relate_path}" if s.relate_path else s.neo4j_uri, "stats": brain.mem.stats(), "nams": brain.nams.enabled})
        elif args.cmd == "stats":
            _p(brain.mem.stats())
        elif args.cmd == "observe":
            _p(brain.observe_frame(Path(args.image).read_bytes(), source=args.image,
                                   location=args.location, skip_if_similar=False))
        elif args.cmd == "watch":
            from .sources import open_source

            spec = args.source or s.camera_source
            if not spec:
                print("No camera set. Use --source or CAMERA_SOURCE (webcam:0, http://<robot>:8080/stream?topic=..., folder:./frames).")
                return 2
            src = open_source(spec)
            interval = args.interval or s.watch_interval_s
            print(f"watching {src.name} every {interval}s - Ctrl+C to stop")
            brain.watch(src, interval, lambda r: print(json.dumps(r, default=str)[:400]))
            brain._watch.join()  # type: ignore[union-attr]
        elif args.cmd == "purge-demo":
            c = brain.mem.purge_demo(dry_run=not args.yes)
            if not args.yes:
                print(f"DRY RUN. Would delete: {c['observations']} demo/scenario observations and {c['objects']} objects seen only by them.")
                print("Real observations are untouched. Re-run with --yes to delete.")
            else:
                print("Deleted:", c)
        elif args.cmd == "consolidate":
            rows = brain.mem.consolidate_duplicates(args.place, strict=not args.loose, dry_run=not args.yes)
            for r in rows:
                print(f"{r['place']}: {r['label']} {r['drop_color']} -> {r['keep_color']}")
            print(("merged " if args.yes else "DRY RUN, would merge ") + f"{len(rows)} duplicate objects" + ("" if args.yes else ". Re-run with --yes."))
        elif args.cmd == "reset-spatial":
            c = brain.mem.reset_spatial(dry_run=not args.yes)
            print(("Deleted " if args.yes else "DRY RUN. Would delete ") + f"{c['places']} places, {c['objects']} objects, {c['sightings']} sightings (dialogue kept).")
            if not args.yes:
                print("Re-run with --yes. Afterwards: uv run puppy-mind nams-sync --rebuild")
        elif args.cmd == "split-place":
            groups = brain.mem.suggest_split(args.place, args.gap)
            for i, g in enumerate(groups, 1):
                name = args.place if i == 1 else f"{args.place} {i}"
                print(f"group {i} -> {name}: " + ", ".join(f"{o['color']} {o['label']}" for o in g))
            if len(groups) < 2:
                print("nothing to split: one group only (try a smaller --gap)")
            elif not args.yes:
                print("DRY RUN. Re-run with --yes to apply; rename the new places in the Places tab.")
            else:
                for i, g in enumerate(groups[1:], 2):
                    print(f"moved {brain.mem.split_place(args.place, f'{args.place} {i}', [o['id'] for o in g])} objects to '{args.place} {i}'")
        elif args.cmd == "seed":
            if not args.yes:
                print("seed writes FAKE scripted data into " + (f"the Relate store {s.relate_path}." if s.relate_path
                      else "the Aura database in .env (" + s.neo4j_uri + ")."))
                print("Re-run with --yes only on a disposable database; remove it later with: puppy-mind purge-demo --yes")
                return 1
            from .scenario import replay

            brain.mem.init_schema()
            for r in replay(brain, args.scenario):
                print(r["ts"][:19], "new:", [x.split(" (")[0] for x in r["new_objects"]],
                      "missed:", [m["label"] for m in r["missed"]])
        elif args.cmd == "ask":
            if args.question:
                r = brain.ask(args.question)
                print(r["answer"])
                if args.evidence:
                    _p(r["evidence"])
            else:
                print("Ask about your environment (empty line to quit)")
                while (q := input("you> ").strip()):
                    print("puppy>", brain.ask(q)["answer"])
        elif args.cmd == "reset":
            if not args.yes:
                print("refusing: this deletes ALL robot memory. Re-run with --yes")
                return 1
            brain.mem.reset()
            print("memory cleared")
        elif args.cmd == "eval":
            from .evaluate import run

            return run(brain, args.questions)
    except KeyboardInterrupt:
        pass
    finally:
        brain.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
