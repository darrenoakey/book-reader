"""Measured-pitch check for designed reference clips.

A voice-design model can ignore its instruction: a "rich baritone" description
has produced a clip that speaks around 215 Hz, and a clip designed for one
description can be carried forward under another. Every line a character speaks
is cloned from that clip, so a wrong clip silently voices a whole book wrong.

This module measures a clip's median speaking fundamental frequency and checks
it against the character's cast-plan profile (gender, age band, vocal size).
Only adult male and adult female profiles are bounded: children, teens and
unknown genders vary too widely for a pitch rule to be honest.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
WINDOW = 1024
HOP = 160
MIN_F0_HZ = 60.0
MAX_F0_HZ = 450.0
# Frames quieter than this fraction of the clip peak carry no reliable pitch.
SILENCE_GATE = 0.01
# Normalised autocorrelation at the chosen lag must reach this to count as voiced.
VOICING_THRESHOLD = 0.3
MIN_VOICED_FRAMES = 20

ADULT_BANDS = ("young_adult", "adult", "middle_aged", "older")

# Highest median speaking f0 an adult male voice of this size may measure.
MALE_CEILING_HZ = {"rich": 160.0, "medium": 175.0, "light": 190.0, "unknown": 175.0}
# Lowest median speaking f0 an adult female voice of this size may measure.
FEMALE_FLOOR_HZ = {"rich": 150.0, "medium": 160.0, "light": 175.0, "unknown": 160.0}


# ##################################################################
# decode
# mono float samples at the analysis rate, decoded by the resolved ffmpeg
def _decode(path: Path) -> np.ndarray:
    from src.media_tools import ffmpeg

    raw = subprocess.run(
        [ffmpeg(), "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(raw, dtype=np.float32).astype(np.float64)


# ##################################################################
# frame pitches
# per-frame f0 by normalised autocorrelation with parabolic lag refinement
def frame_pitches(samples: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    shortest = int(sample_rate / MAX_F0_HZ)
    longest = int(sample_rate / MIN_F0_HZ)
    peak = float(np.max(np.abs(samples))) if len(samples) else 0.0
    if peak <= 0.0:
        return np.array([])
    size = 1 << int(np.ceil(np.log2(2 * WINDOW)))
    taper = np.hanning(WINDOW)
    pitches = []
    for start in range(0, len(samples) - WINDOW, HOP):
        frame = samples[start : start + WINDOW]
        frame = frame - frame.mean()
        if np.sqrt((frame * frame).mean()) < peak * SILENCE_GATE:
            continue
        spectrum = np.fft.rfft(frame * taper, size)
        correlation = np.fft.irfft(spectrum * np.conj(spectrum), size)[: longest + 2]
        if correlation[0] <= 0.0:
            continue
        lag = shortest + int(np.argmax(correlation[shortest:longest]))
        if correlation[lag] / correlation[0] < VOICING_THRESHOLD:
            continue
        before, here, after = correlation[lag - 1], correlation[lag], correlation[lag + 1]
        curvature = before - 2 * here + after
        refined = lag + 0.5 * (before - after) / curvature if curvature != 0 else float(lag)
        pitches.append(sample_rate / refined)
    return np.array(pitches)


# ##################################################################
# median f0
# the clip's median voiced pitch in Hz, or None when too little is voiced
def median_f0(path: Path) -> float | None:
    pitches = frame_pitches(_decode(Path(path)))
    if len(pitches) < MIN_VOICED_FRAMES:
        return None
    return float(np.median(pitches))


# ##################################################################
# expected bounds
# (floor, ceiling) in Hz for a profile, or None when no honest bound exists
def expected_bounds(profile: dict | None) -> tuple[float | None, float | None] | None:
    if not profile or profile.get("age_band") not in ADULT_BANDS:
        return None
    size = profile.get("vocal_size") if profile.get("vocal_size") in MALE_CEILING_HZ else "unknown"
    if profile.get("gender") == "male":
        return None, MALE_CEILING_HZ[size]
    if profile.get("gender") == "female":
        return FEMALE_FLOOR_HZ[size], None
    return None


# ##################################################################
# narrator profile
# the configured narrator choice is the narrator's profile, but only while the
# clip's description is exactly that configured template
def narrator_profile(project: Path, description: str, config_path: Path | None = None) -> dict | None:
    from src import narrator_voice

    choice = narrator_voice.resolve_for_project(Path(project), config_path)
    if description != narrator_voice.description(choice):
        return None
    if choice == narrator_voice.DEEP_MALE:
        return {"gender": "male", "age_band": "adult", "vocal_size": "rich"}
    if choice == narrator_voice.FEMALE:
        return {"gender": "female", "age_band": "adult", "vocal_size": "unknown"}
    return None


# ##################################################################
# profile for character
# the profile a character's clip must satisfy: the cast plan's entry, or the
# configured narrator contract for the narrator
def profile_for(project: Path, char_id: str, description: str, plan: dict | None) -> dict | None:
    if char_id == "narrator":
        return narrator_profile(project, description)
    return ((plan or {}).get("characters") or {}).get(char_id)


# ##################################################################
# pitch violations
# human-readable reasons a clip's measured pitch contradicts its profile
def pitch_violations(path: Path, profile: dict | None) -> tuple[float | None, list[str]]:
    bounds = expected_bounds(profile)
    if bounds is None:
        return None, []
    measured = median_f0(path)
    label = f"{profile.get('age_band')}/{profile.get('gender')}/{profile.get('vocal_size')}"
    if measured is None:
        return None, [f"no voiced speech measured for the {label} profile"]
    floor, ceiling = bounds
    problems = []
    if ceiling is not None and measured > ceiling:
        problems.append(f"median pitch {measured:.0f}Hz is above the {ceiling:.0f}Hz ceiling for the {label} profile")
    if floor is not None and measured < floor:
        problems.append(f"median pitch {measured:.0f}Hz is below the {floor:.0f}Hz floor for the {label} profile")
    return measured, problems


__all__ = [
    "expected_bounds",
    "frame_pitches",
    "median_f0",
    "narrator_profile",
    "pitch_violations",
    "profile_for",
]
