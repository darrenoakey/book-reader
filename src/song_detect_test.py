"""Tests for song/lyric detection.

Stage 1 (deterministic finder) is exercised for real. Stage 2 (LLM confirm)
replays a REAL recorded model reply through the content-addressed cache
(``src/casting_llm``): the recording under ``testdata/song-recordings`` was
created by the configured backend, and the test replays it with zero network.
The parsing, span wiring, and verbatim-lyrics contract are what we verify —
the recorded reply is the model's genuine answer, never a fabricated one.
"""

import asyncio
import json
from pathlib import Path

from src import song_detect
from src.casting_llm import _key

RECORDINGS = Path(__file__).parent / "testdata" / "song-recordings"
SINGERS = ["narrator", "menolly"]

BALLAD = (
    "The hall was silent as she stepped forward. The room held its breath.\n\n"
    "The little queen all golden\n\n"
    "Flew hissing at the sea.\n\n"
    "To stop each wave\n\n"
    "Her clutch to save\n\n"
    "She ventured bravely.\n\n"
    "The crowd rose to their feet and cheered her name aloud. The noise was immense.\n"
)

# a quoted back-and-forth that stage 1 over-selects but the model rejects.
DIALOGUE = (
    "The two friends faced each other across the table.\n\n"
    '"You are ready?"\n\n'
    '"I think so, sir."\n\n'
    '"Then let us begin now."\n\n'
    '"Lead the way, please."\n\n'
    "They both stood and walked to the door together.\n"
)


# ##################################################################
# stage 1 finds the ballad block
# a run of consecutive short lyric lines is nominated; surrounding multi-sentence
# prose is not.
def test_find_candidates_locates_ballad() -> None:
    candidates = song_detect.find_candidates(BALLAD)
    assert len(candidates) == 1
    cand = candidates[0]
    assert "little queen all golden" in cand.text
    assert "ventured bravely" in cand.text
    assert len(cand.lines) >= song_detect.MIN_LINES
    assert "hall was silent" not in cand.text
    assert "rose to their feet" not in cand.text


# ##################################################################
# a prose paragraph run is not a candidate
def test_find_candidates_ignores_prose() -> None:
    text = (
        "He walked to the door and opened it slowly.\n\n"
        "The rain hammered the roof all night long without stopping.\n\n"
        "She looked out the window at the grey horizon.\n"
    )
    assert song_detect.find_candidates(text) == []


# ##################################################################
# stage 2 replays the real recorded model reply and resolves a song entry.
# The recorded reply is the model's genuine answer to the ballad prompt.
def test_detect_songs_uses_real_recording() -> None:
    candidate = song_detect.find_candidates(BALLAD)[0]
    prompt = song_detect.build_confirm_prompt(candidate, SINGERS)
    recording = RECORDINGS / f"{_key(prompt, 0.2, 200)}.json"
    # the recording must exist and be a real (recorded) reply, not empty.
    entry = json.loads(recording.read_text(encoding="utf-8"))
    assert entry["routes_used"]
    assert isinstance(entry["response"], str) and entry["response"].strip()

    songs = asyncio.run(song_detect.detect_songs(BALLAD, SINGERS, cache_root=RECORDINGS))
    resolved = song_detect.parse_confirm(entry["response"])
    if resolved is None:
        # the model judged this passage not-a-song; detection must agree.
        assert songs == []
        return
    assert len(songs) == 1
    song = songs[0]
    assert song["title"] == resolved["title"]
    assert song["singer"] == resolved["singer"]
    assert "little queen all golden" in song["lyrics"]
    assert "ventured bravely" in song["lyrics"]
    start, end = song["span"]
    assert BALLAD[start:end].startswith("The little queen all golden")
    assert BALLAD[start:end].endswith("She ventured bravely.")
    assert start < end


# ##################################################################
# a dialogue exchange over-selected by stage 1 is rejected by the real model.
def test_detect_songs_rejects_dialogue() -> None:
    candidates = song_detect.find_candidates(DIALOGUE)
    assert len(candidates) == 1  # stage 1 over-selects the quoted exchange
    songs = asyncio.run(song_detect.detect_songs(DIALOGUE, SINGERS, cache_root=RECORDINGS))
    assert songs == []


# ##################################################################
# parse_confirm is a pure function over the model text
def test_parse_confirm_json_variants() -> None:
    song = song_detect.parse_confirm(
        '{"is_song": true, "title": "Song", "singer": "narrator", "style": "ballad"}'
    )
    assert song == {"title": "Song", "singer": "narrator", "style": "ballad"}
    # a JSON object embedded in prose is still parsed.
    wrapped = song_detect.parse_confirm(
        'Here is my answer: {"is_song": true, "title": "T", "singer": "narrator", "style": "ballad"} done'
    )
    assert wrapped is not None and wrapped["title"] == "T"
    # a negative verdict yields None.
    assert song_detect.parse_confirm('{"is_song": false, "title": "", "singer": "", "style": ""}') is None
    # unparseable text yields None (never a fabricated song).
    assert song_detect.parse_confirm("no json here") is None
