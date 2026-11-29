import pytest

from src.arbiter_tts import _client, _submit, sanitize_why


# ##################################################################
# sanitize provenance
# remove C0 controls and normalize whitespace while preserving a bounded human-readable job reason.
def test_sanitize_why_controls_and_bound() -> None:
    assert sanitize_why("hour\nscene\x00source\ttext") == "hour scene source text"
    assert sanitize_why("é" * 300).encode("utf-8").decode("utf-8") == sanitize_why("é" * 300)
    assert len(sanitize_why("é" * 300).encode("utf-8")) <= 256


# ##################################################################
# submit sanitized qwen provenance real
# exercise real arbiter HTTP validation with controls in provenance, while server dedup makes this a tiny non-rendering request.
def test_qwen_provenance_real() -> None:
    raw = "hour 1 scene\nsource\x00excerpt\tfor provenance"
    job_id = _submit(
        _client(120),
        "qwen-image",
        {
            "prompt": "A tiny quiet watercolor pebble on a plain cream background.",
            "width": 512,
            "height": 512,
            "steps": 20,
            "seed": 124994,
        },
        why=raw,
    )
    source = _client(120).status(job_id).get("source")
    assert source == {"who": "book-reader", "why": sanitize_why(raw)}


# ##################################################################
# reject client error real
# a server-side client-error response must propagate once instead of entering the long transient retry loop.
def test_http_4xx_fails_fast() -> None:
    with pytest.raises(RuntimeError, match="HTTP 4"):
        _submit(_client(120), "not-a-real-arbiter-job", {}, why="invalid\nrequest")


# ##################################################################
# classify empty staged input
# only the captured empty-staged-input HTTP 400 is transient; every other denial fails closed.
def test_only_empty_staged_input_rejection_is_retryable() -> None:
    from src.arbiter_tts import is_empty_staged_input_rejection

    captured = RuntimeError(
        "submit tts-breeze rejected with HTTP 400: job rejected: 2 input paths unreadable "
        "/mnt/arbiter-store/inbox/c686d7adc26a_professor_lynn.wav bad input file (empty, 0 bytes)"
    )
    assert is_empty_staged_input_rejection(captured)
    assert not is_empty_staged_input_rejection(RuntimeError("submit tts-breeze rejected with HTTP 400: bad seed"))
    assert not is_empty_staged_input_rejection(RuntimeError("submit tts-breeze rejected with HTTP 403: unreadable empty"))


# ##################################################################
# breeze one line real
# real staging and live Breeze synthesis of one line from an unchanged real reference voice.
def test_breeze_many_one_line_real(tmp_path) -> None:
    import subprocess
    from pathlib import Path

    from src.arbiter_tts import tts_breeze_many

    # gitignored real outputs live only in the canonical checkout, not in greenline worktrees.
    common = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        capture_output=True, text=True, check=True, cwd=Path(__file__).parent,
    ).stdout.strip()
    output_dir = Path(common).parent / "output" / "weakest_beast_tamer"
    out = tmp_path / "line.wav"
    tts_breeze_many([{"text": "A short test line.", "speaker": "narrator", "output_path": out}], output_dir)
    assert out.stat().st_size > 1000


# ##################################################################
# breeze lexicon line binds sidecar immediately real
# the SAME real tts_breeze_many batch write route, with a lexicon-bound job:
# the moment the line wav lands, its provenance sidecar must already exist and
# validate as a cache hit — an interruption right after this point resumes
# without re-synthesizing. Real live synthesis, no mocks.
def test_breeze_lexicon_line_binds_sidecar_at_write(tmp_path) -> None:
    import json
    import subprocess
    from pathlib import Path

    from src.arbiter_tts import tts_breeze_many
    from src.audio_synth import _line_cache_valid

    common = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        capture_output=True, text=True, check=True, cwd=Path(__file__).parent,
    ).stdout.strip()
    output_dir = Path(common).parent / "output" / "weakest_beast_tamer"
    out = tmp_path / "lex-line.wav"
    display = "Menolly sang a ballad."
    synthesis = "MEH-nol-lee sang a ballad."
    job = {
        "text": synthesis,
        "speaker": "narrator",
        "display_text": display,
        "lexicon_digest": "real-breeze-digest",
        "output_path": out,
    }
    tts_breeze_many([job], output_dir)
    assert out.stat().st_size > 1000
    assert _line_cache_valid(out, display, synthesis, "narrator", "real-breeze-digest")
    bound = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert bound == {
        "display_text": display,
        "synthesis_text": synthesis,
        "speaker": "narrator",
        "lexicon_digest": "real-breeze-digest",
    }
    assert not out.with_suffix(".wav.partial").exists()


# ##################################################################
# write boundary binds sidecar per completed line
# The real _write_job_wav path every engine slicer uses: a lexicon-bound job's
# wav lands atomically and its provenance sidecar is bound at the same write
# boundary — a batch failure afterwards can never strand a finished line
# unbound (resume would delete it as untrusted). No mocks: real wav bytes,
# real files.
def test_write_job_wav_binds_lexicon_sidecar_at_write_boundary(tmp_path) -> None:
    import json

    from src.arbiter_tts import _write_job_wav
    from src.audio_synth import _line_cache_valid

    class _P:
        sampwidth = 2
        nchannels = 1
        framerate = 24000

    line_path = tmp_path / ".lines_01-chapter" / "00000.wav"
    job = {
        "speaker": "narrator",
        "text": "MEH-nol-lee sang a ballad.",
        "display_text": "Menolly sang a ballad.",
        "lexicon_digest": "digest-abc",
        "output_path": line_path,
    }
    _write_job_wav(job, b"\x00\x00" * 2000, _P, expected_frames=2000)
    assert line_path.stat().st_size >= 100
    assert not line_path.with_suffix(".wav.partial").exists()  # atomic temp cleaned by rename
    assert _line_cache_valid(line_path, "Menolly sang a ballad.", "MEH-nol-lee sang a ballad.", "narrator", "digest-abc")
    bound = json.loads(line_path.with_suffix(".json").read_text(encoding="utf-8"))
    assert bound["lexicon_digest"] == "digest-abc"
    # a non-lexicon job (digest "") still writes the wav atomically but no sidecar
    plain = {"speaker": "narrator", "text": "plain", "output_path": tmp_path / "plain.wav"}
    _write_job_wav(plain, b"\x00\x00" * 2000, _P, expected_frames=2000)
    assert (tmp_path / "plain.wav").stat().st_size >= 100
    assert not (tmp_path / "plain.json").exists()


# ##################################################################
# exact frame count at write boundary
# Whole-frame truncation still satisfies byte alignment, so the writer must use
# the engine's declared count and reject before creating either output artifact.
def test_write_job_wav_rejects_aligned_short_payload(tmp_path) -> None:
    from src.arbiter_tts import _write_job_wav

    class _P:
        sampwidth = 2
        nchannels = 2
        framerate = 24000

    line_path = tmp_path / "short.wav"
    job = {
        "speaker": "narrator",
        "text": "Short line.",
        "display_text": "Short line.",
        "lexicon_digest": "digest-abc",
        "output_path": line_path,
    }
    with pytest.raises(ValueError, match="expected 8000 bytes for 2000 frames"):
        _write_job_wav(job, b"\x00" * 7992, _P, expected_frames=2000)
    assert not line_path.exists()
    assert not line_path.with_suffix(".json").exists()
    assert not line_path.with_suffix(".wav.partial").exists()
