"""GPT-Live calls (live.py) and the robot's streaming client, without the network: transcript turns, the booth notes, audio helpers,

the switch, and the robot's stdlib WebSocket framing."""

import asyncio

import base64

import dataclasses

import importlib.util
import json

import io

import socket

import threading

import time

import wave



import numpy as np

import pytest

from fastapi.testclient import TestClient



from puppy_mind import server

from puppy_mind.booth import BoothHost

from puppy_mind.devfake import FakeMemory

from puppy_mind.live import LiveCall, live_tools, louder_pcm, merge_turns, wav_to_pcm16k

from puppy_mind.wizard import BOOTH, _ADDED_QUESTION, system_prompt

from tests.test_booth import FakeChat, S





def pieces(*items):

    """(start_ms, role, text) -> transcript pieces; each word-ish piece lasts 200 ms like GPT-Live's."""

    return [(float(ms), i, role, text, float(ms) + 200) for i, (ms, role, text) in enumerate(items)]





def test_turns_follow_the_timeline_not_the_arrival_order():

    # the wake clip's transcript arrives while the robot already answers: ordered by start_ms it is still one sentence

    p = pieces((5200, "assistant", " GraphRAG"), (600, "user", " Hey PuppyPi,"), (1800, "user", " what is"), (5400, "assistant", " uses graphs."),

               (2600, "user", " GraphRAG?"))

    assert merge_turns(p) == [{"role": "user", "content": "Hey PuppyPi, what is GraphRAG?"},

                              {"role": "assistant", "content": "GraphRAG uses graphs."}]





def test_a_scrap_of_the_robot_inside_the_visitors_sentence_joins_its_answer_and_sound_labels_go():

    p = pieces((0, "user", " Can you wave at"), (900, "assistant", " I'd"), (1000, "user", " me"), (1200, "assistant", " love to [hum] wave."),

               (5000, "user", " Thanks, bye"))

    assert merge_turns(p) == [{"role": "user", "content": "Can you wave at me"}, {"role": "assistant", "content": "I'd love to wave."},

                              {"role": "user", "content": "Thanks, bye"}]





def test_a_short_answer_in_its_own_pause_stays_a_turn():

    # seen at the booth: "GenAI, please" (an answer to the robot's question) was glued onto the next turn

    p = pieces((0, "assistant", " Cypher basics or GenAI stuff?"), (2000, "user", " GenAI, please"), (3500, "assistant", " Try the GraphRAG course."))

    assert [x["content"] for x in merge_turns(p)] == ["Cypher basics or GenAI stuff?", "GenAI, please", "Try the GraphRAG course."]





class FakeBridge:

    def __init__(self, booth):

        woke = []

        self.woke = woke

        self.brain = type("B", (), {"s": booth.s, "booth": booth, "place_info": lambda self: {"name": "Conference hall"},

                                    "on_wake": lambda self: woke.append(1)})()

        self.audible_until = 0.0

        self.played, self.told = [], []



    async def play(self, pcm, loud=None):

        self.played.append(pcm)



    async def tell(self, msg):

        self.told.append(msg)





def _ev(call, t, ms, delta):

    asyncio.run(call.on_event({"type": f"session.{t}_transcript.delta", "start_ms": ms, "end_ms": ms + 200, "delta": delta}))





def _booth(**kw):

    seen = []

    booth = BoothHost(dataclasses.replace(S, claw_machine=True), FakeMemory(S), client=FakeChat([]),

                      extract_fn=lambda tr: seen.append(tr) or {"topics": ["GraphRAG"], "questions": ["what is GraphRAG"]}, **kw)

    booth.learn_in_background = booth.write_in_background = False

    return booth, seen





def test_a_live_call_starts_on_the_wake_word_in_gpt_lives_own_transcript_and_plays_what_it_held():

    booth, seen = _booth()

    bridge = FakeBridge(booth)

    call = LiveCall(bridge, b"\x00\x00" * 1600)

    asyncio.run(call.on_event({"type": "session.output_audio.delta", "delta": base64.b64encode(b"\x10\x00" * 800).decode()}))

    assert call.held and not bridge.played and call.enc is None  # nothing plays and nothing is kept before the wake word

    _ev(call, "input", 600, " Hey Puppy Pi, what is GraphRAG?")

    assert call.confirmed and bridge.woke and bridge.told == [{"type": "call", "open": True, "mute_while_talking": True}] and len(bridge.played) == 1

    assert booth.conversation_active()

    _ev(call, "output", 4000, " GraphRAG retrieves with graphs.")

    call.commit()

    assert [m["role"] for m in call.enc.messages] == ["user", "assistant"]

    assert "what is GraphRAG" in seen[-1] and call.enc.notes["topics"] and booth.mem.list_conversations()

    _ev(call, "input", 9000, " Thanks, bye!")

    _ev(call, "output", 10000, " Bye! Try the claw machine.")

    call.commit()

    assert call.enc.closing and call.close_at is not None

    assert call.tick() is None  # the goodbye is still being played (0.5 s)

    call.close_at -= 1

    assert call.tick() == "goodbye"





def test_an_utterance_without_the_wake_word_is_dropped_unheard_and_unkept():

    booth, seen = _booth()

    bridge = FakeBridge(booth)

    call = LiveCall(bridge, b"\x00\x00" * 1600)

    call.started_at = call.opened

    _ev(call, "input", 600, " so I told him the booth opens at nine")

    _ev(call, "output", 3000, " That sounds like a plan!")

    asyncio.run(call.on_event({"type": "session.output_audio.delta", "delta": base64.b64encode(b"\x10\x00" * 800).decode()}))

    assert not call.confirmed and not bridge.played and not bridge.told and call.enc is None

    call.answer_at -= 2.5  # GPT-Live began answering 2.5 s ago, still no wake word in its transcript

    assert call.tick() == "no wake word"

    assert not booth.encounters and not seen and not booth.conversation_active()





def test_the_robot_voice_is_louder_and_the_classic_voice_becomes_the_stream_format():

    quiet = (np.sin(np.linspace(0, 50, 1600)) * 3000).astype("<i2").tobytes()

    loud = np.frombuffer(louder_pcm(quiet, 2.5), dtype="<i2")

    assert np.abs(loud).max() > 2 * 3000 and np.abs(loud).max() < 32767 and louder_pcm(quiet, 1.0) == quiet

    b = io.BytesIO()

    with wave.open(b, "wb") as w:

        w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(bytes(48000))

    assert len(wav_to_pcm16k(b.getvalue())) == 32000  # one second at 16 kHz





def test_live_instructions_ask_their_own_question_and_say_when_to_delegate():

    assert _ADDED_QUESTION in BOOTH  # the classic bullet that live mode swaps out

    live = system_prompt("PuppyPi", "the conference", "", live=True)

    assert "<|SpawnThinking|>" in live and "is added automatically" not in live

    assert "is added automatically" in system_prompt("PuppyPi", "the conference", "")

    names = {t["name"] for t in live_tools()}

    assert names == {"do_trick", "move", "routine", "stop_moving", "trick_went_wrong", "new_visitor", "ask_world"} and all(t["type"] == "function" and "parameters" in t for t in live_tools())





@pytest.fixture()

def client(monkeypatch):

    monkeypatch.setenv("PUPPY_FAKE_MEMORY", "1")

    monkeypatch.delenv("ROSBRIDGE_URL", raising=False)

    with TestClient(server.app, client=("127.0.0.1", 5000)) as c:

        yield c





def test_live_voice_is_off_unless_switched_on_and_the_robot_is_told_so(client):

    server.brain.s = dataclasses.replace(server.brain.s, live_voice=False)

    assert client.get("/api/voice/mode").json()["live"] is False

    with client.websocket_connect("/api/voice/live") as ws:

        with pytest.raises(Exception) as e:

            ws.receive_bytes()

    assert getattr(e.value, "code", None) == 4001  # the robot falls back to the classic turns





def _robot_module():

    spec = importlib.util.spec_from_file_location("puppy_voice", "robot/puppy_voice.py")

    m = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(m)

    return m





def test_the_robots_websocket_client_frames_messages_both_ways():

    pv = _robot_module()

    srv = socket.socket(); srv.bind(("127.0.0.1", 0)); srv.listen(1)

    port, got = srv.getsockname()[1], {}



    def laptop():  # a tiny server: handshake, read one masked frame, answer with an unmasked binary frame and a close

        c, _ = srv.accept()

        req = b""

        while b"\r\n\r\n" not in req:

            req += c.recv(1024)

        c.sendall(b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n")

        h = c.recv(2); n = h[1] & 0x7F

        if n == 126:

            n = int.from_bytes(c.recv(2), "big")

        mask = c.recv(4); data = b""

        while len(data) < n:

            data += c.recv(n - len(data))

        got["frame"] = bytes(b ^ mask[i % 4] for i, b in enumerate(data))

        reply = b"A" + bytes(300)

        c.sendall(bytes([0x82, 126]) + len(reply).to_bytes(2, "big") + reply + bytes([0x88, 2]) + (4001).to_bytes(2, "big"))

        c.close()

    threading.Thread(target=laptop, daemon=True).start()

    ws = pv.MiniWS("ws://127.0.0.1:%d/api/voice/live" % port)

    ws.send_bytes(b"U" + bytes(range(200)))

    op, data = ws.recv()

    assert op == 2 and data == b"A" + bytes(300)

    with pytest.raises(ConnectionError):

        ws.recv()

    assert ws.close_code == 4001 and got["frame"] == b"U" + bytes(range(200))



def test_the_pieces_of_one_sentence_open_one_session_not_one_each(monkeypatch):
    # seen at the booth: each streamed piece that arrived before the first check started opened its own session (3 to 4 per
    # sentence), the wake word was split between them and never heard
    from puppy_mind import live

    opened = []

    async def fake_run(self, ws=None):
        opened.append(self)
        self.starting = False
        await asyncio.sleep(0.05)

    monkeypatch.setattr(live.LiveCall, "run", fake_run)
    booth, _ = _booth()
    brain = type("B", (), {"s": booth.s, "booth": booth, "listening": True, "voice": None, "place_info": lambda self: {},
                           "drive": type("D", (), {"moving": False})(), "booth_tick": lambda self: None})()
    frames = [{"type": "websocket.receive", "bytes": b"S" + bytes(640)} for _ in range(4)] + [{"type": "websocket.disconnect"}]

    class WS:
        async def receive(self):
            await asyncio.sleep(0)
            return frames.pop(0)

        async def send_bytes(self, b):
            pass

        async def send_text(self, s):
            pass

    bridge = live.LiveBridge(brain)
    monkeypatch.setattr(bridge, "_renew_spare", lambda: None)

    async def no_spare():
        return None
    monkeypatch.setattr(bridge, "_take_spare", no_spare)

    async def go():
        await bridge.serve(WS())
        await asyncio.sleep(0.1)
    asyncio.run(go())
    assert len(opened) == 1


def test_the_robots_own_goodbye_ends_the_call():
    booth, _ = _booth()
    call = LiveCall(FakeBridge(booth), b"\x00\x00" * 1600)
    _ev(call, "input", 600, " Hey PuppyPi, how do I start with Aura?")
    _ev(call, "output", 3000, " Try AuraDB Free and the GraphAcademy course.")
    _ev(call, "input", 8000, " Great, that helps a lot, I will")
    _ev(call, "output", 10000, " Awesome. Good luck, and try the claw machine!")
    call.commit()
    assert call.enc.closing and call.close_at is not None


class FakeOpenAI:
    """A GPT-Live socket that answers session.start and then, once input audio flows, says `words` as audio and transcript."""

    def __init__(self, words, fail=False, transcript_first=False, hang=False):
        self.words, self.fail, self.sent, self.queue = words, fail, [], []
        self.transcript_first, self.hang = transcript_first, hang

    async def send(self, raw):
        m = json.loads(raw)
        self.sent.append(m["type"])
        if m["type"] == "session.start" and not self.hang:
            self.queue.append({"type": "error", "error": {"message": "no"}} if self.fail else {"type": "session.started"})
        if m["type"] == "session.input_audio.append" and self.sent.count("session.input_audio.append") == 3:
            loud = base64.b64encode((np.ones(800) * 3000).astype("<i2").tobytes()).decode()
            words = self.words.split()
            if self.transcript_first:  # the whole transcript before any of the audio (GPT-Live's text runs ahead in bursts)
                self.queue += [{"type": "session.output_transcript.delta", "delta": " " + w} for w in words]
                self.queue += [{"type": "session.output_audio.delta", "delta": loud} for _ in words]
            else:
                for w in words:
                    self.queue += [{"type": "session.output_audio.delta", "delta": loud}, {"type": "session.output_transcript.delta", "delta": " " + w}]

    async def recv(self):
        while not self.queue:
            await asyncio.sleep(0.01)
        return json.dumps(self.queue.pop(0))

    async def close(self):
        pass


class Robot:
    def __init__(self):
        self.audio, self.texts = [], []

    async def send_bytes(self, b):
        self.audio.append(b)

    async def send_text(self, s):
        self.texts.append(json.loads(s))


def _bridge(monkeypatch, fake, classic=None):
    from puppy_mind import live

    async def connect(s):
        return fake
    monkeypatch.setattr(live, "openai_connect", connect)
    voice = type("V", (), {"speak": lambda self, text: classic.append(text) or _wav()})() if classic is not None else None
    brain = type("B", (), {"s": S, "voice": voice, "drive": type("D", (), {"moving": False})()})()
    bridge = live.LiveBridge(brain)
    bridge.ws = Robot()
    return bridge


def _wav():
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000); w.writeframes(bytes(4800))
    return b.getvalue()


def test_a_cheer_is_spoken_by_gpt_live_word_for_word(monkeypatch):
    fake = FakeOpenAI("Go go go you got this")
    bridge = _bridge(monkeypatch, fake)
    async def go():
        r = await bridge.say("Go, go, go! You've got this!")
        await asyncio.sleep(0.05)  # the session is closed in the background
        return r
    assert asyncio.run(go()) == "said"
    assert len(bridge.ws.audio) == 6 and "session.commentary.append" in fake.sent and "session.input_audio.append" in fake.sent
    assert fake.sent[-1] == "session.close" and bridge.audible_until > 0  # the microphone stays muted while it plays


def test_a_line_whose_transcript_runs_ahead_of_its_audio_is_still_played_to_its_last_word(monkeypatch):
    # found in review: the transcript looked complete after the first chunk and the rest of the line was dropped
    words = "Who wants a Graph Wizard Give it a go"
    bridge = _bridge(monkeypatch, FakeOpenAI(words, transcript_first=True))
    assert asyncio.run(bridge.say("Who wants a Graph Wizard? Give it a go!")) == "said"
    assert len(bridge.ws.audio) == len(words.split())  # one loud chunk per word, every one played


def test_a_slow_gpt_live_start_falls_back_to_the_classic_voice_quickly(monkeypatch):
    from puppy_mind import live
    monkeypatch.setattr(live, "SAY_SETUP_S", 0.3)
    classic = []
    bridge = _bridge(monkeypatch, FakeOpenAI("", hang=True), classic)
    t0 = __import__("time").monotonic()
    asyncio.run(bridge._say_item("Step right up!"))
    assert classic == ["Step right up!"] and __import__("time").monotonic() - t0 < 2


def test_the_classic_voice_says_it_when_gpt_live_cannot(monkeypatch):
    classic = []
    bridge = _bridge(monkeypatch, FakeOpenAI("", fail=True), classic)
    asyncio.run(bridge._say_item("So close! Give it another try!"))
    assert classic == ["So close! Give it another try!"] and bridge.ws.audio
    assert bridge.ws.texts == [{"type": "say", "text": "So close! Give it another try!"}]


def test_a_visitor_who_speaks_while_a_line_is_prepared_goes_first(monkeypatch):
    # found in review: the cheer's setup counted as busy, so "Hey PuppyPi" in that second was thrown away
    bridge = _bridge(monkeypatch, FakeOpenAI("Step right up"), classic=[])
    assert not bridge.busy()
    bridge.call = object()  # a visitor's wake check opened meanwhile
    assert asyncio.run(bridge.say("Step right up!")) == "skipped" and not bridge.ws.audio


def test_after_goodbye_the_halls_chatter_cannot_keep_the_call_open():
    # seen at the booth: after "Thanks, bye" every bit of chatter got an answer and each answer pushed the closing back
    booth, _ = _booth()
    call = LiveCall(FakeBridge(booth), b"\x00\x00" * 1600)
    sent = []

    async def fake_send(ev):
        sent.append(ev)
    call.send, call.starting = fake_send, False
    _ev(call, "input", 600, " Hey PuppyPi, what is Aura?")
    _ev(call, "output", 3000, " Neo4j's cloud database.")
    _ev(call, "input", 8000, " Thanks, bye!")
    _ev(call, "output", 9000, " Bye, try the claw machine!")
    call.commit()
    first = call.close_at
    _ev(call, "input", 11000, " so anyway the coffee is over there")
    _ev(call, "output", 12000, " Sorry, I didn't catch that.")
    call.commit()
    assert call.close_at == first  # not pushed back
    asyncio.run(call.mic(b"\x10\x00" * 320))
    assert base64.b64decode(sent[-1]["audio"]) == bytes(640)  # the microphone is silenced after the goodbye


def test_a_sentence_right_after_a_greeting_needs_the_wake_word_to_open_a_call():
    import time as _t
    booth, _ = _booth()
    booth._recent_greeting = (_t.monotonic(), "Hi there!")
    bridge = FakeBridge(booth)
    call = LiveCall(bridge, b"\x00\x00" * 1600)
    _ev(call, "input", 600, " to have in assure that the sensor")
    assert not call.confirmed and not bridge.told
    _ev(call, "input", 2000, " Hey PuppyPi, hello")
    assert call.confirmed


def test_gpt_live_cost_is_counted_by_kind_and_shown_on_this_machine_only(client):
    from puppy_mind.live import LiveUsage, USAGE
    u = LiveUsage()
    u.add("calls", 90)
    u.add("checks", 2)
    u.add("checks", 4)
    u.add("lines", 6)
    r = u.report(0.05)
    assert r["count"] == {"calls": 1, "checks": 2, "lines": 1} and r["minutes"] == 1.7 and r["usd"] == 0.09
    server.brain.s = dataclasses.replace(server.brain.s, live_voice=True)
    j = client.get("/api/voice/usage").json()
    assert set(j) >= {"live", "minutes", "usd", "count", "since"} and j["count"] == USAGE.count
    with TestClient(server.app, client=("192.168.1.50", 5000)) as c:
        assert c.get("/api/voice/usage").status_code == 403


def test_visitors_may_interrupt_only_with_barge_in_on_and_the_robots_echo_canceller_on(monkeypatch):
    import time as _t
    bridge = _bridge(monkeypatch, FakeOpenAI(""))
    bridge.audible_until = _t.monotonic() + 5  # the robot is talking
    assert bridge.mute_mic()
    bridge.robot_aec = True
    assert bridge.mute_mic()  # LIVE_BARGE_IN is off by default
    bridge.brain.s = dataclasses.replace(S, live_barge_in=True)
    assert not bridge.mute_mic()
    bridge.robot_aec = False
    assert bridge.mute_mic()


def test_a_probe_that_is_already_closing_is_not_confirmed_late():
    # seen at the booth: the wake word arrived after the check had given up; the call opened, said "Hi there" and closed at once
    booth, _ = _booth()
    bridge = FakeBridge(booth)
    call = LiveCall(bridge, b"\x00\x00" * 1600)
    call.closed_reason = "no wake word"
    _ev(call, "input", 600, " Hey, PuppyPi")
    assert not call.confirmed and not bridge.told


def test_a_sentence_that_does_not_start_with_the_wake_word_is_dropped_after_six_words():
    booth, _ = _booth()
    call = LiveCall(FakeBridge(booth), b"\x00\x00" * 1600)
    call.started_at = call.opened
    _ev(call, "input", 600, " so I told him the")
    assert call.tick() is None  # five words: the wake word may still come
    _ev(call, "input", 2000, " coffee is over there by the stage")
    assert call.tick() == "no wake word"  # six words and nothing like the wake word: no need to hear the rest
    call2 = LiveCall(FakeBridge(booth), b"\x00\x00" * 1600)
    _ev(call2, "input", 600, " excuse me hey puppy pi what is cypher")
    assert call2.confirmed  # the wake word a few words in still counts


def test_a_slow_session_still_hears_the_first_hey_puppypi(capsys):
    # at the robot the first "Hey PuppyPi" after a quiet spell was dropped and the second worked: the session was still connecting
    booth, _ = _booth()
    call = LiveCall(FakeBridge(booth), b"\x00\x00" * 1600)
    call.speech_end_at = call.opened  # the sentence ended right away...
    call.opened -= 3.0
    call.speech_end_at -= 2.5
    assert call.tick() is None  # ...but the session is not ready yet: the 2 s have not started
    call.started_at = time.monotonic() - 2.5  # ready 2.5 s ago, and no transcript yet
    assert call.tick() is None  # no transcript at all: wait up to 4 s for it
    _ev(call, "input", 600, " hey puppy pi")
    assert call.confirmed


def test_a_probe_says_why_it_was_dropped_but_never_what_was_said():
    booth, _ = _booth()
    call = LiveCall(FakeBridge(booth), b"\x00\x00" * 1600)
    call.started_at = call.opened - 5
    call.speech_end_at = time.monotonic() - 4.5
    assert call.tick() == "no wake word"
    assert "no transcript came" in call.drop_detail and "ready after" in call.drop_detail
    call2 = LiveCall(FakeBridge(booth), b"\x00\x00" * 1600)
    call2.started_at = call2.opened - 5
    _ev(call2, "input", 600, " secret plans")
    call2.speech_end_at = time.monotonic() - 2.5
    assert call2.tick() == "no wake word"
    assert "words but no wake word" in call2.drop_detail and "secret" not in call2.drop_detail


def test_the_microphone_stays_open_while_the_robot_moves_so_stop_is_heard(monkeypatch):
    bridge = _bridge(monkeypatch, FakeOpenAI(""))
    bridge.brain.drive.moving = True  # walking, not talking: "Stop!" must reach GPT-Live (robot, 2026-11-06)
    assert not bridge.mute_mic()


def test_a_probe_hears_the_pause_after_the_sentence(monkeypatch):
    from puppy_mind import live
    monkeypatch.setattr(live, "TRAIL_SILENCE_S", 0.1)
    bridge = _bridge(monkeypatch, FakeOpenAI(""))
    got = []

    class Call:
        starting, open, confirmed, robot_audio_at = True, True, False, 0.0

        async def mic(self, pcm):
            got.append(pcm)

    call = Call()

    async def go():
        t = asyncio.create_task(bridge._trail(call))
        await asyncio.sleep(0.05)
        assert not got  # nothing while the session is still starting (mic() would drop it)
        call.starting = False
        await t
    asyncio.run(go())
    assert got and all(not any(c) for c in got) and sum(len(c) for c in got) >= live.BPS * 0.08


def test_the_pause_is_never_mixed_into_speech_still_arriving(monkeypatch):
    import time as _t
    from puppy_mind import live
    monkeypatch.setattr(live, "TRAIL_SILENCE_S", 0.05)
    bridge = _bridge(monkeypatch, FakeOpenAI(""))
    got = []

    class Call:
        starting, open, confirmed, robot_audio_at = False, True, False, 0.0

        async def mic(self, pcm):
            got.append(pcm)

    call = Call()

    async def go():
        t = asyncio.create_task(bridge._trail(call))
        for _ in range(5):  # they started a new sentence: the robot is sending again
            call.robot_audio_at = _t.monotonic()
            await asyncio.sleep(0.02)
        assert not got
        await t
    asyncio.run(go())
    assert got  # once it went quiet, the pause was sent


def test_the_spin_jingle_is_original_music_that_waits_for_the_robot_to_finish_talking(monkeypatch):
    import time as _t
    from puppy_mind import live
    from puppy_mind.jingle import RATE, spin_jingle
    pcm = spin_jingle()
    x = np.frombuffer(pcm, dtype="<i2")
    assert RATE == live.RATE and 5 < len(x) / RATE < 10 and 15000 < np.abs(x).max() < 32767  # loud, never clipping
    monkeypatch.setattr(live, "SOUND_QUIET_S", 0.1)
    bridge = _bridge(monkeypatch, FakeOpenAI(""))

    async def go():
        bridge.loop = asyncio.get_running_loop()
        await bridge.play(bytes(int(live.BPS * 0.2)), True)  # it is saying something (0.2 s)
        assert bridge.sound("nonsense") is None  # unknown sounds are ignored
        ev = bridge.sound("spin")
        await asyncio.sleep(0.1)
        assert not ev.is_set()  # still talking: the music waits
        t0 = _t.monotonic()
        while not ev.is_set() and _t.monotonic() - t0 < 2:
            await asyncio.sleep(0.02)
        assert ev.is_set()
    asyncio.run(go())
    sent = b"".join(a[1:] for a in bridge.ws.audio)
    assert sent.endswith(pcm)  # after the speech
    bridge.audible_until = 0.0  # the speech's echo tail is over
    assert not bridge.mute_mic()  # the music does not mute the microphone: "Stop!" is still heard while it plays


def test_a_robot_that_mixes_music_plays_the_jingle_at_once_even_mid_sentence(monkeypatch):
    from puppy_mind.jingle import spin_jingle
    bridge = _bridge(monkeypatch, FakeOpenAI(""))
    bridge.robot_music = True

    async def go():
        bridge.loop = asyncio.get_running_loop()
        await bridge.play(bytes(int(32000 * 2.0)), True)  # it is in the middle of a 2 s sentence
        ev = bridge.sound("spin")
        await asyncio.sleep(0.05)
        assert ev.is_set()  # no waiting for the sentence to end: the spin starts now
    asyncio.run(go())
    assert bridge.ws.audio[-1] == b"B" + spin_jingle()  # its own stream, not the speech queue (b"A")


def test_the_horn_honks_at_once_over_speech_and_never_cuts_the_spin_music(monkeypatch):
    from puppy_mind.jingle import RATE, horn
    pcm = horn()
    assert 0.4 < len(pcm) / 2 / RATE < 1.0
    bridge = _bridge(monkeypatch, FakeOpenAI(""))
    bridge.robot_music = True

    async def go():
        bridge.loop = asyncio.get_running_loop()
        await bridge.play(bytes(32000 * 2), True)  # mid-sentence
        ev = bridge.sound("horn")
        await asyncio.sleep(0.05)
        assert ev.is_set()
    asyncio.run(go())
    assert bridge.ws.audio[-1] == b"C" + pcm  # an effect (b"C"), not music (b"B" replaces the music playing)

    old = _bridge(monkeypatch, FakeOpenAI(""))  # an older robot client: the honk joins its speech queue

    async def go_old():
        old.loop = asyncio.get_running_loop()
        old.sound("horn")
        await asyncio.sleep(0.05)
    asyncio.run(go_old())
    assert b"".join(a[1:] for a in old.ws.audio) == pcm and old.ws.audio[0][:1] == b"A"


def test_when_gpt_live_has_no_words_for_a_sentence_the_backup_speech_to_text_checks_it_for_the_wake_word(monkeypatch):
    from puppy_mind import live
    monkeypatch.setattr(live, "BACKUP_WAKE_AFTER_S", 0.0)
    bridge = _bridge(monkeypatch, FakeOpenAI(""))
    said = {"text": "Hey PuppyPi!"}
    bridge.brain.voice = type("V", (), {"transcribe": lambda self, wav, name="speech.wav", prompt=None: said["text"]})()
    bridge.brain.booth = _booth()[0]
    call = live.LiveCall(bridge, b"\x01\x00" * 16000)  # one second of (quiet) audio
    assert asyncio.run(bridge._backup_wake(call)) == "Hey PuppyPi!"
    said["text"] = "pass me the salt"
    assert asyncio.run(bridge._backup_wake(call)) == ""  # a bystander: nothing, and the words are not kept
    said["text"] = "Hey PuppyPi, PuppyPi, Neo4j, Cypher, GraphRAG, GraphAcademy, Aura"  # the speech model echoing a vocabulary hint
    assert asyncio.run(bridge._backup_wake(call)) == ""
    said["text"] = "Hey PuppyPi!"
    call.pieces.append((0.0, 0, "user", "hey poppy", None))  # GPT-Live heard other words: the backup still checks (seen at the robot)
    assert asyncio.run(bridge._backup_wake(call)) == "Hey PuppyPi!"
    call.not_for_me = True  # a long sentence clearly not for the robot: no backup
    assert asyncio.run(bridge._backup_wake(call)) == ""
    short = live.LiveCall(bridge, b"\x01\x00" * 1000)  # a click, not a sentence
    assert asyncio.run(bridge._backup_wake(short)) == ""


def test_a_call_opened_by_the_backup_check_is_confirmed_as_soon_as_its_session_starts(monkeypatch):
    from puppy_mind import live
    bridge = _bridge(monkeypatch, FakeOpenAI("Hi there"))
    bridge.brain.booth = _booth()[0]
    confirmed = []

    async def confirm(self, heard):
        confirmed.append(heard)
        self.closed_reason = "test"
        self.open = False
    monkeypatch.setattr(live.LiveCall, "confirm", confirm)
    call = live.LiveCall(bridge, b"\x01\x00" * 16000)
    call.preconfirmed = "Hey PuppyPi"

    async def go():
        t = asyncio.create_task(call.run(FakeOpenAI("Hi there")))
        for _ in range(100):
            if confirmed:
                break
            await asyncio.sleep(0.01)
        t.cancel()
    asyncio.run(go())
    assert confirmed == ["Hey PuppyPi"]


def test_clear_trick_requests_are_recognised_in_what_the_visitor_said():
    from puppy_mind.live import spoken_action as a
    assert a("Maybe do some push-ups") == ("do_trick", {"name": "push-up"})
    assert a("Can you stand") == ("do_trick", {"name": "stand"}) and a("I understand") is None
    assert a("Make us pen") == a("Make his pin") == ("move", {"direction": "spin"})  # 'make a spin', as the transcript heard it
    assert a("Shake hands") == ("do_trick", {"name": "shake_hands"}) and a("Can you dance") == ("do_trick", {"name": "moonwalk"})
    assert a("What is a push-up?") is None and a("Don't sit") is None and a("Tell me about Neo4j") is None


def test_the_safety_net_does_the_trick_when_the_backend_never_asked_for_it(monkeypatch):
    import time as _t
    from puppy_mind import live
    booth, _ = _booth()
    done = []
    booth._tool = lambda enc, name, args: done.append((name, args)) or {"ok": True}
    bridge = FakeBridge(booth)
    call = live.LiveCall(bridge, b"")
    call.confirmed, call.enc = True, None
    call.pieces.append((0.0, 0, "user", "Do some push-ups please", None))
    call.heard_at = _t.monotonic() - live.FALLBACK_AFTER_S - 0.1  # they stopped talking a while ago, and no tool call came
    asyncio.run(call._trick_safety_net())
    assert done == [("do_trick", {"name": "push-up"})]
    asyncio.run(call._trick_safety_net())
    assert len(done) == 1  # once per turn
    call.pieces.append((5000.0, 1, "user", "now shake hands", None))
    call.heard_at = _t.monotonic() - live.FALLBACK_AFTER_S - 0.1
    call.tool_at = _t.monotonic() - 1  # the backend did ask for a tool this time: nothing to do
    asyncio.run(call._trick_safety_net())
    assert len(done) == 1


def test_the_microphone_is_silent_while_gpt_live_is_still_answering(monkeypatch):
    import time as _t
    from puppy_mind import live
    bridge = _bridge(monkeypatch, FakeOpenAI(""))
    bridge.call = type("C", (), {"confirmed": True, "answer_loud_at": _t.monotonic()})()
    assert bridge.mute_mic()  # mid-answer: nothing may interrupt it (long answers stopped mid-word at the robot)
    bridge.call.answer_loud_at = _t.monotonic() - live.ANSWERING_QUIET_S - 0.1
    assert not bridge.mute_mic()  # it has finished (and nothing is playing): the visitor is heard again


def test_a_live_demo_never_says_booth_and_a_booth_still_does():
    import dataclasses as dc
    from puppy_mind import live
    from puppy_mind.wizard import system_prompt
    demo = system_prompt("PuppyPi", "the conference", "", live=True, demo=True)
    assert "booth" not in demo.lower() and "giving a live demo for Neo4j" in demo and "Neo4j team here" in demo
    assert "booth" in system_prompt("PuppyPi", "the conference", "", live=True).lower()  # LIVE_DEMO off: booth wording as before
    s = dc.replace(S, live_demo=True)
    assert "booth" not in live._worded(s, live.BACKEND.format(robot="PuppyPi")).lower()
    assert "booth" not in live._worded(s, live.SAY_INSTRUCTIONS.format(robot="PuppyPi")).lower()


def _hall_bridge(monkeypatch, frames, gate):
    import dataclasses as dc
    from puppy_mind import live
    opened = []

    async def fake_run(self, ws=None):
        opened.append(self)
        self.starting = False
        await asyncio.sleep(0.05)
    monkeypatch.setattr(live.LiveCall, "run", fake_run)
    booth, _ = _booth()
    s = dc.replace(booth.s, live_wake_min_rms=gate)
    brain = type("B", (), {"s": s, "booth": booth, "listening": True, "voice": None, "place_info": lambda self: {},
                           "drive": type("D", (), {"moving": False})(), "booth_tick": lambda self: None})()
    msgs = [{"type": "websocket.receive", "bytes": f} for f in frames] + [{"type": "websocket.disconnect"}]

    class WS:
        async def receive(self):
            await asyncio.sleep(0)
            return msgs.pop(0)

        async def send_bytes(self, b):
            pass

        async def send_text(self, t):
            pass
    bridge = live.LiveBridge(brain)
    monkeypatch.setattr(bridge, "_renew_spare", lambda: None)

    async def no_spare():
        return None
    monkeypatch.setattr(bridge, "_take_spare", no_spare)

    async def go():
        await bridge.serve(WS())
        await asyncio.sleep(0.1)
    asyncio.run(go())
    return opened


def test_in_a_loud_hall_only_a_sentence_spoken_close_to_the_robot_opens_a_wake_check(monkeypatch):
    tone = lambda level: (np.ones(480) * level).astype("<i2").tobytes()  # 30 ms at a given loudness
    chatter = [b"S" + tone(2000) for _ in range(60)]  # 1.8 s of the hall, never close
    assert _hall_bridge(monkeypatch, chatter + [b"E"], gate=6000) == []  # nobody spoke close by: no GPT-Live session at all
    close = chatter + [b"S" + tone(9000)] + [b"S" + tone(9000) for _ in range(3)]
    opened = _hall_bridge(monkeypatch, close, gate=6000)
    assert len(opened) == 1
    first = opened[0].first
    assert len(first) <= int(1.0 * 32000) + 960 and first.endswith(tone(9000))  # the second just before, and the loud start
    assert len(_hall_bridge(monkeypatch, chatter, gate=0)) == 1  # no gate (a quiet room): every sentence is checked, as before


def test_a_probe_never_sends_more_than_a_burst_gpt_live_accepts(monkeypatch):
    from puppy_mind import live
    bridge = _bridge(monkeypatch, FakeOpenAI(""))
    bridge.brain.booth = _booth()[0]
    sent = []
    call = live.LiveCall(bridge, b"\x01\x00" * 16000 * 8)  # 8 s backed up (a long sentence while the session opened)

    async def mic(pcm):
        sent.append(len(pcm))
    call.mic = mic

    async def go():
        t = asyncio.create_task(call.run(FakeOpenAI("")))
        for _ in range(50):
            if sent:
                break
            await asyncio.sleep(0.01)
        t.cancel()
    asyncio.run(go())
    assert sent and sent[0] <= live.MAX_BURST_S * live.BPS  # GPT-Live drops bursts over 5 s
