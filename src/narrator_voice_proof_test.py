"""CPU-only tests for the detached narrator voice proof helpers.

The full proof renders real TTS (minutes, GPU) and stays explicitly invoked; these tests pin
the pure evidence/formatting helpers so the module is covered without model calls.
"""

from __future__ import annotations

import wave
from pathlib import Path

from src.narrator_voice_proof import wav_evidence


def _write_wav(path: Path, seconds: float = 0.5, rate: int = 24000, silence: bool = False) -> None:
    frames = int(seconds * rate)
    payload = b"\x00\x00" * frames if silence else bytes((i % 251) + 1 for i in range(frames * 2))
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(payload)


def test_wav_evidence_reports_duration_and_variety(tmp_path):
    target = tmp_path / "speech.wav"
    _write_wav(target, seconds=1.0)
    evidence = wav_evidence(target)
    assert evidence["seconds"] == 1.0
    assert evidence["rate"] == 24000
    assert evidence["channels"] == 1
    assert evidence["width"] == 2
    assert evidence["bytes"] == target.stat().st_size
    assert evidence["distinct_bytes"] > 200


def test_wav_evidence_distinguishes_silence(tmp_path):
    speech = tmp_path / "speech.wav"
    quiet = tmp_path / "quiet.wav"
    _write_wav(speech, seconds=0.5)
    _write_wav(quiet, seconds=0.5, silence=True)
    assert wav_evidence(quiet)["distinct_bytes"] == 1
    assert wav_evidence(speech)["distinct_bytes"] > wav_evidence(quiet)["distinct_bytes"]
