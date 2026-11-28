from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

# The project's .env must WIN over variables already in the shell/Windows environment: a stale NEO4J_URI from another
# project silently pointed this app at a different database. (Set env vars explicitly in .env to change behaviour.)
if not os.getenv("PUPPY_NO_DOTENV"):  # tests set it: they must not depend on one laptop's .env (booth settings broke them)
    load_dotenv(override=True)


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    neo4j_uri: str = os.getenv("NEO4J_URI", "")
    neo4j_user: str = os.getenv("NEO4J_USERNAME", "neo4j")
    neo4j_password: str = os.getenv("NEO4J_PASSWORD", "")
    neo4j_database: str = os.getenv("NEO4J_DATABASE", "neo4j")

    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    vision_model: str = os.getenv("OPENAI_VISION_MODEL", "gpt-4o")
    chat_model: str = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o")

    nams_api_key: str = os.getenv("NAMS_API_KEY", "")
    nams_base_url: str = os.getenv("NAMS_BASE_URL", "https://memory.neo4jlabs.com")
    nams_workspace_id: str = os.getenv("NAMS_WORKSPACE_ID", "")

    robot_name: str = os.getenv("ROBOT_NAME", "PuppyPi")
    default_location: str = os.getenv("DEFAULT_LOCATION", "Demo Area")
    camera_source: str = os.getenv("CAMERA_SOURCE", "")
    watch_interval_s: float = float(os.getenv("WATCH_INTERVAL_S", "5"))
    brain_token: str = os.getenv("BRAIN_TOKEN", "")

    vocab: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            v.strip().lower()
            for v in os.getenv(
                "OBJECT_VOCAB",
                "laptop,bottle,cup,chair,table,backpack,phone,book,monitor,keyboard,plant,box",
            ).split(",")
            if v.strip()
        )
    )
    strict_vocab: bool = _bool("STRICT_VOCAB", False)
    min_confidence: float = float(os.getenv("MIN_CONFIDENCE", "0.5"))
    miss_threshold: int = int(os.getenv("MISS_THRESHOLD", "3"))
    # forgetting: a fact's confidence halves every this many days it is not confirmed again (knowledge.belief)
    fact_half_life_days: float = float(os.getenv("FACT_HALF_LIFE_DAYS", "7"))
    # procedural memory: a trick that went wrong this many times in a place (and more often than it worked) is not tried there again
    trick_avoid_after_fails: int = int(os.getenv("TRICK_AVOID_AFTER_FAILS", "2"))
    # a frame only counts as evidence of absence if it shares at least this fraction of the objects known (present) at the place
    min_overlap: float = float(os.getenv("MIN_OVERLAP", "0.5"))
    auto_place: bool = _bool("AUTO_PLACE", True)
    # horizontal field of view of the camera, used to turn 'left/centre/right third of the frame' into a bearing. A guess until measured.
    camera_fov_deg: float = float(os.getenv("CAMERA_FOV_DEG", "70"))
    place_confirm_frames: int = int(os.getenv("PLACE_CONFIRM_FRAMES", "2"))
    # agreeing frames a place never seen before needs. 2 (like a move): replaying the real tour, 3 lost a short bathroom visit
    # and 2 made no false room once the start-up rule, the same-place check and the moving/vague labels were in
    new_place_confirm_frames: int = int(os.getenv("NEW_PLACE_CONFIRM_FRAMES", "2"))
    # rooms are learned as neighbours only if the robot got from one to the other this quickly (else it may have passed through others)
    adjacency_max_gap_s: float = float(os.getenv("ADJACENCY_MAX_GAP_S", "60"))

    people_consent: bool = _bool("PEOPLE_CONSENT", False)
    # booth host: greet people the camera sees and talk; only anonymous notes are kept (lead generation is on hold)
    people_greet: bool = _bool("PEOPLE_GREET", True)
    greet_cooldown_s: float = float(os.getenv("GREET_COOLDOWN_S", "60"))  # at most one greeting per this many seconds, whoever it is for
    max_greetings_per_hour: int = int(os.getenv("MAX_GREETINGS_PER_HOUR", "40"))
    person_regreet_s: float = float(os.getenv("PERSON_REGREET_S", "1800"))  # the same badge name is not greeted again within this
    group_min: int = int(os.getenv("GROUP_MIN", "3"))  # this many engaged people get one group hello instead of one each
    # booth mode: look slightly up at people and greet with a trick (Hiwonder action group; '' for none)
    booth_mode: bool = _bool("BOOTH_MODE", False)
    look_up_deg: float = float(os.getenv("LOOK_UP_DEG", "10"))
    greet_action: str = os.getenv("GREET_ACTION", "")  # no trick when greeting by default; tricks still play on request
    # the robot only starts a conversation when it hears this; follow-ups need no wake word for WAKE_WINDOW_S. Empty: no wake word.
    wake_word: str = os.getenv("WAKE_WORD", "Hey PuppyPi")
    wake_window_s: float = float(os.getenv("WAKE_WINDOW_S", "45"))
    # listen for the wake word whether or not a browser has the Booth tab open (seen at the booth: the tab went to the background
    # mid-conversation, the robot stopped listening and never heard the goodbye). false: only while the tab is open.
    listen_always: bool = _bool("LISTEN_ALWAYS", True)
    # on "Hey PuppyPi": this trick first ('' = none), then the robot looks up at the visitor by ENGAGED_LOOK_UP_DEG for the conversation,
    # and back to IDLE_LOOK_UP_DEG when it goes quiet. Hiwonder's pose node rejects more than 31 deg of pitch, so it is capped at 30.
    # No trick by default: boxing on the wake word tipped the robot over at the booth (it stands on its back legs).
    wake_action: str = os.getenv("WAKE_ACTION", "")
    spin_music: bool = _bool("SPIN_MUSIC", True)  # a spin plays a short original jingle on the robot's speaker (jingle.py)
    engaged_look_up_deg: float = float(os.getenv("ENGAGED_LOOK_UP_DEG", "25"))
    idle_look_up_deg: float = float(os.getenv("IDLE_LOOK_UP_DEG", "0"))
    gesture_cooldown_s: float = float(os.getenv("GESTURE_COOLDOWN_S", "60"))
    max_gestures_per_hour: int = int(os.getenv("MAX_GESTURES_PER_HOUR", "30"))
    encounter_idle_s: float = float(os.getenv("ENCOUNTER_IDLE_S", "300"))
    stt_model: str = os.getenv("OPENAI_STT_MODEL", "gpt-4o-mini-transcribe")  # 2-3x faster than whisper-1 in tests
    tts_model: str = os.getenv("OPENAI_TTS_MODEL", "tts-1")
    tts_voice: str = os.getenv("OPENAI_TTS_VOICE", "alloy")
    # claw machine cheerleader: the robot calls people over to the booth's claw machine, cheers players on (Booth tab buttons) and the
    # Wizard mentions it. CHEER_EVERY_S: how often it calls people over by itself when nobody talks to it. 0 (the default) = only by
    # button: at the booth, the robot speaking up on its own was unwanted.
    claw_machine: bool = _bool("CLAW_MACHINE", False)
    # a live demo, not a booth: every voice prompt says "giving a live demo" and "the Neo4j team here" instead of the booth wording
    live_demo: bool = _bool("LIVE_DEMO", False)
    claw_prize: str = os.getenv("CLAW_PRIZE", "a Graph Wizard")
    cheer_every_s: float = float(os.getenv("CHEER_EVERY_S", "0"))
    # GPT-Live (OpenAI gpt-live-1): the conversation as one full-duplex voice stream instead of record, transcribe, chat, speak. Measured
    # at about 1 s from the end of a question to the first sound, against 5 to 7 s. The robot asks /api/voice/mode at start and
    # streams to /api/voice/live when this is on; the wake word is still checked on the laptop before a call opens (billed per minute).
    live_voice: bool = _bool("LIVE_VOICE", False)
    live_model: str = os.getenv("LIVE_MODEL", "gpt-live-1")
    live_voice_name: str = os.getenv("LIVE_VOICE_NAME", "marin")
    live_backend_model: str = os.getenv("LIVE_BACKEND_MODEL", "gpt-6-luna")  # runs the tools (tricks, questions about the room)
    # let visitors interrupt the robot: its microphone reaches GPT-Live while it talks. Only with the robot's echo canceller on (it
    # removes most of its own voice: 24260 -> 2976 measured), and still a risk that GPT-Live hears itself, so off by default.
    live_barge_in: bool = _bool("LIVE_BARGE_IN", False)
    # a loud hall: a wake-word check starts only when a sentence gets this loud (RMS) at the robot, as someone speaking close to it
    # does (9700-16300 at the conference) and distant chatter mostly does not. 0 = every sentence is checked (a quiet room)
    live_wake_min_rms: float = float(os.getenv("LIVE_WAKE_MIN_RMS", "0"))
    live_price_per_min: float = float(os.getenv("LIVE_PRICE_PER_MIN", "0.05"))  # GPT-Live's price (USD per session minute) for the Booth tab
    # louder robot voice: the WonderEcho Pro's speaker is already at 100% and too quiet in a hall. 1 = as generated; higher raises the
    # quiet parts and softly limits the peaks (no clipping). 2.5 is clearly louder and still clean.
    voice_gain: float = float(os.getenv("VOICE_GAIN", "2.5"))
    # the booth language: speech is transcribed as this language (ISO 639-1) and the Wizard always answers in it. Without it the speech
    # model guesses per recording, and a short noisy clip can come out as another language, which the Wizard then answers in.
    voice_language: str = os.getenv("VOICE_LANGUAGE", "en")
    # what is really on at the booth/event (demos, talks, times). Without it the Wizard says to ask the staff instead of inventing it.
    booth_info: str = os.getenv("BOOTH_INFO", "")
    event_name: str = os.getenv("EVENT_NAME", "the conference")
    store_images: bool = _bool("STORE_IMAGES", False)


def get_settings() -> Settings:
    return Settings()
