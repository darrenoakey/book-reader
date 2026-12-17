# Change-impact gate for the movie assembly surface; unrelated changes retain
# the full repository check, including live model integrations.
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MOVIE_PATHS = {
    "run",
    "src/m4b_assemble_test.py",
    "src/movie_assemble.py",
    "src/movie_resolution.py",
    "src/movie_assemble_test.py",
    "src/movie_resolution_test.py",
    "src/pipeline.py",
    "src/step_runner.py",
    "src/title_page_test.py",
    "src/gate_check.py",
    "src/gate_check_test.py",
    "src/dep_install.py",
    "src/dep_install_test.py",
    "src/hour_runner.py",
    "src/hour_runner_test.py",
    "src/cast_freeze.py",
    "src/cast_freeze_test.py",
    "src/cast_index.py",
    "src/cast_index_test.py",
    "src/identity_group_report.py",
    "src/identity_group_report_test.py",
    "src/wide_bio.py",
    "src/wide_bio_test.py",
    "src/wide_bio_delta.py",
    "src/wide_bio_delta_test.py",
    "src/wide_bio_recovery.py",
    "src/wide_bio_recovery_test.py",
    "src/wide_bio_tokenizer.py",
    "src/wide_bio_tokenizer_test.py",
    "src/testdata/weakest_scoped_audit_snapshot.json",
    "src/hour_continue.py",
    "src/hour_continue_test.py",
    "src/catchup_runner.py",
    "src/catchup_runner_test.py",
    "src/hourly_spans.py",
    "src/hourly_spans_test.py",
    "src/scriptor_attribution.py",
    "src/scriptor_attribution_test.py",
    "src/beamer_attribution.py",
    "src/beamer_attribution_test.py",
    "src/attribution_mode.py",
    "src/attribution_mode_test.py",
    "src/narrator_voice_proof_test.py",
    "src/llm.py",
    "src/llm_test.py",
    "src/script_generate.py",
    "src/script_generate_test.py",
    "src/movie_images.py",
    "src/movie_images_test.py",
    "src/arbiter_tts.py",
    "src/arbiter_tts_test.py",
    "src/audio_synth.py",
    "src/audio_synth_test.py",
    "src/render_headroom.py",
    "src/render_headroom_test.py",
    "src/pronunciation.py",
    "src/pronunciation_test.py",
    "src/pronunciation_audio_test.py",
    "src/breeze_voices.py",
    "src/character_analysis.py",
    "src/character_analysis_test.py",
    "src/server.py",
    "src/server_test.py",
    "src/state_test.py",
    "src/title_page.py",
    "src/movie_storyboard.py",
    "src/movie_storyboard_test.py",
    "src/text_ingest.py",
    "src/text_ingest_test.py",
    "greenline.toml",
    ".gitignore",
    "jeff_book.py",
    "jeff_book_test.py",
    "src/breeze_voices_test.py",
    "src/conftest_test.py",
    "src/data_recovery.py",
    "src/data_recovery_test.py",
    "src/demo_outputs.py",
    "src/demo_outputs_test.py",
    "src/kokoro_voices_test.py",
    "src/kokoro_f0_table.py",
    "src/kokoro_f0_table_test.py",
    "src/cast_plan.py",
    "src/cast_plan_test.py",
    "src/cast_plan_module_test.py",
    "src/source_extend.py",
    "src/source_extend_test.py",
    "src/pipeline_test.py",
    "src/step_runner_test.py",
    "src/tts_engine_test.py",
    "src/voice_acoustic_test.py",
    "src/voice_clone_test.py",
    "src/noveliser_import.py",
    "src/noveliser_import_test.py",
}
MOVIE_TESTS = (
    "src/movie_assemble_test.py",
    "src/movie_resolution_test.py",
    "src/title_page_test.py",
    "src/state_test.py",
    "src/gate_check_test.py",
    "src/dep_install_test.py",
    "src/hour_runner_test.py",
    "src/catchup_runner_test.py",
    "src/cast_freeze_test.py",
    "src/cast_index_test.py",
    "src/wide_bio_test.py",
    "src/wide_bio_delta_test.py",
    "src/wide_bio_recovery_test.py",
    "src/wide_bio_tokenizer_test.py",
    "src/hourly_spans_test.py",
    "src/scriptor_attribution_test.py",
    "src/text_ingest_test.py",
    "src/movie_storyboard_test.py",
    "src/movie_images_test.py",
    "src/llm_test.py::test_load_router_config",
    "src/script_generate_test.py",
    "src/noveliser_import_test.py",
)


# Every module that imports data_recovery directly or through another importer,
# with the suite that executes it. Changing data_recovery re-runs all of them.
RECOVERY_TESTS = (
    "src/data_recovery_test.py",
    "src/catchup_runner_test.py",
    "src/audio_synth_test.py",
    "src/audio_synth_song_test.py",
    "src/series_bio_test.py",
    "src/cast_freeze_test.py",
    "src/cast_index_test.py",
    "src/wide_bio_test.py",
    "src/wide_bio_delta_test.py",
    "src/wide_bio_recovery_test.py",
    "src/character_analysis_test.py",
    "src/demo_outputs_test.py",
    "src/hour_continue_test.py",
    "src/hour_runner_test.py",
    "src/movie_assemble_test.py",
    "src/movie_resolution_test.py",
    "src/movie_storyboard_test.py",
    "src/pipeline_test.py",
    "src/script_generate_test.py",
    "src/step_runner_test.py",
    "src/title_page_test.py",
    "src/identity_group_report_test.py",
    "src/source_extend_test.py",
    "src/noveliser_import_test.py",
    "src/cast_plan_test.py",
    "src/narrator_voice_test.py",
    "src/narrator_voice_proof_test.py",
    "src/relationships_test.py",
    # audiobook production consumes data_recovery through the pipeline, cover,
    # verification and publish steps, so a recovery change must re-run them.
    "src/audiobook_cover_test.py",
    "src/audiobook_request_test.py",
    "src/audiobook_verify_test.py",
    "src/m4b_assemble_test.py",
    # pronunciation lexicon raises typed OperationalError from data_recovery
    # for unreadable/invalid lexicons and parent cycles, so a recovery change
    # must re-run its suite too.
    "src/pronunciation_test.py",
    "src/pronunciation_audio_test.py",
    "src/tts_engine_test.py",
    "src/m4b_music_test.py",
    # arbiter_tts writes job wavs through audio_synth.write_line_wav, so it and every
    # transitive consumer (breeze_voices, movie_images, voice_clone, and the
    # voice_assets/voice_pitch graph) are recovery consumers whose suites must run
    # when data_recovery changes.
    "src/arbiter_tts_test.py",
    "src/breeze_voices_test.py",
    "src/movie_images_test.py",
    "src/voice_clone_test.py",
    "src/voice_assets_test.py",
    "src/voice_pitch_test.py",
)


# A path maps to the tests that execute its behavior. Importers are included
# only when their tests call the changed code. Unmapped movie-surface files
# still run the full movie set so a missing edge cannot drop coverage.
IMPACT: dict[str, tuple[str, ...]] = {
    "run": (
        "src/hour_runner_test.py::test_hour_verify_only_cli_uses_venv",
        "src/hour_continue_test.py",
        "src/movie_resolution_test.py",
        "src/dep_install_test.py",
        "src/gate_check_test.py",
        "src/noveliser_import_test.py::test_cli_import_only",
    ),
    "greenline.toml": ("src/gate_check_test.py",),
    # repository hygiene: no runtime surface, but explicitly known so it does not
    # trigger the whole-repository check that an unknown path forces.
    ".gitignore": ("src/gate_check_test.py",),
    "src/movie_assemble.py": (
        "src/movie_assemble_test.py",
        "src/movie_resolution_test.py",
        "src/title_page_test.py",
    ),
    "src/movie_assemble_test.py": ("src/movie_assemble_test.py",),
    "src/m4b_assemble_test.py": ("src/m4b_assemble_test.py",),
    "src/movie_resolution.py": ("src/movie_resolution_test.py", "src/movie_assemble_test.py"),
    "src/movie_resolution_test.py": ("src/movie_resolution_test.py",),
    "src/pipeline.py": ("src/movie_resolution_test.py", "src/pipeline_test.py", "src/noveliser_import_test.py", "src/pronunciation_test.py"),
    "src/pipeline_test.py": ("src/pipeline_test.py",),
    "src/step_runner.py": ("src/movie_resolution_test.py", "src/step_runner_test.py", "src/noveliser_import_test.py", "src/pronunciation_test.py"),
    "src/noveliser_import.py": ("src/noveliser_import_test.py", "src/pipeline_test.py", "src/step_runner_test.py"),
    "src/noveliser_import_test.py": ("src/noveliser_import_test.py",),
    "src/step_runner_test.py": ("src/step_runner_test.py",),
    "src/data_recovery.py": RECOVERY_TESTS,
    "src/data_recovery_test.py": ("src/data_recovery_test.py",),
    "src/demo_outputs.py": ("src/demo_outputs_test.py",),
    "src/demo_outputs_test.py": ("src/demo_outputs_test.py",),
    "src/server.py": ("src/server_test.py",),
    "src/server_test.py": ("src/server_test.py",),
    "src/conftest_test.py": ("src/conftest_test.py",),
    "jeff_book.py": ("jeff_book_test.py",),
    "jeff_book_test.py": ("jeff_book_test.py",),
    "src/voice_description_test.py": ("src/voice_description_test.py",),
    "src/kokoro_voices_test.py": ("src/kokoro_voices_test.py",),
    "src/kokoro_f0_table.py": ("src/kokoro_f0_table_test.py", "src/kokoro_voices_test.py"),
    # pronunciation lexicon: its own pure-function tests, plus the audio choke
    # point that applies respellings and binds them into the line cache.
    "src/pronunciation.py": ("src/pronunciation_test.py", "src/pronunciation_audio_test.py", "src/audio_synth_test.py"),
    "src/pronunciation_test.py": ("src/pronunciation_test.py",),
    "src/pronunciation_audio_test.py": ("src/pronunciation_audio_test.py",),
    "src/kokoro_f0_table_test.py": ("src/kokoro_f0_table_test.py",),
    "src/cast_plan.py": ("src/cast_plan_test.py", "src/cast_plan_module_test.py", "src/cast_plan_age_test.py"),
    "src/cast_plan_age_test.py": ("src/cast_plan_age_test.py",),
    # cross-character age coherence: the plan validator and the acoustic band check share its table
    "src/age_constraints.py": (
        "src/age_constraints_test.py", "src/cast_plan_age_test.py", "src/cast_plan_module_test.py",
        "src/cast_plan_test.py", "src/voice_acoustic_test.py",
    ),
    "src/age_constraints_test.py": ("src/age_constraints_test.py",),
    "src/relationships.py": (
        "src/relationships_test.py", "src/role_aliases_test.py", "src/cast_plan_age_test.py",
        "src/cast_plan_test.py", "src/character_analysis_test.py",
    ),
    "src/relationships_test.py": ("src/relationships_test.py",),
    "src/role_aliases.py": ("src/role_aliases_test.py", "src/character_analysis_test.py"),
    "src/role_aliases_test.py": ("src/role_aliases_test.py",),
    "src/cast_plan_test.py": ("src/cast_plan_test.py",),
    "src/cast_plan_module_test.py": ("src/cast_plan_module_test.py",),
    "src/voice_description.py": (
        "src/voice_description_test.py",
        "src/cast_plan_test.py",
        "src/voice_assets_test.py",
        "src/hour_runner_test.py",
        "src/cast_freeze_test.py",
    ),
    "src/voice_acoustic.py": (
        "src/voice_acoustic_test.py",
        "src/cast_plan_test.py",
        "src/age_constraints_test.py",
    ),
    "src/source_extend.py": ("src/source_extend_test.py",),
    "src/source_extend_test.py": ("src/source_extend_test.py",),
    "src/tts_engine_test.py": ("src/tts_engine_test.py",),
    "src/voice_acoustic_test.py": ("src/voice_acoustic_test.py",),
    "src/voice_clone_test.py": ("src/voice_clone_test.py",),
    "src/title_page.py": ("src/title_page_test.py", "src/movie_assemble_test.py", "src/movie_resolution_test.py"),
    "src/title_page_test.py": ("src/title_page_test.py",),
    "src/gate_check.py": ("src/gate_check_test.py",),
    "src/gate_check_test.py": ("src/gate_check_test.py",),
    "src/dep_install.py": ("src/dep_install_test.py",),
    "src/dep_install_test.py": ("src/dep_install_test.py",),
    "src/hour_runner.py": (
        "src/hour_runner_test.py",
        "src/data_recovery_test.py",
        "src/cast_index_test.py",
        "src/cast_plan_module_test.py",
    ),
    "src/hour_runner_test.py": ("src/hour_runner_test.py",),
    "src/cast_freeze.py": (
        "src/cast_freeze_test.py",
        "src/cast_index_test.py",
        "src/hour_runner_test.py",
        "src/hour_continue_test.py",
        "src/data_recovery_test.py",
        "src/cast_plan_module_test.py",
    ),
    "src/cast_freeze_test.py": ("src/cast_freeze_test.py",),
    "src/cast_index.py": ("src/cast_index_test.py",),
    "src/cast_index_test.py": ("src/cast_index_test.py",),
    "src/identity_group_report.py": ("src/identity_group_report_test.py", "src/cast_freeze_test.py"),
    "src/identity_group_report_test.py": ("src/identity_group_report_test.py",),
    "src/wide_bio.py": ("src/wide_bio_test.py", "src/wide_bio_tokenizer_test.py", "src/cast_index_test.py"),
    "src/wide_bio_test.py": ("src/wide_bio_test.py",),
    "src/wide_bio_delta.py": ("src/wide_bio_delta_test.py", "src/wide_bio_recovery_test.py", "src/wide_bio_test.py", "src/cast_index_test.py"),
    "src/wide_bio_delta_test.py": ("src/wide_bio_delta_test.py",),
    "src/wide_bio_recovery.py": ("src/wide_bio_recovery_test.py",),
    "src/wide_bio_recovery_test.py": ("src/wide_bio_recovery_test.py",),
    "src/wide_bio_tokenizer.py": ("src/wide_bio_tokenizer_test.py", "src/wide_bio_test.py"),
    "src/wide_bio_tokenizer_test.py": ("src/wide_bio_tokenizer_test.py",),
    "src/testdata/weakest_scoped_audit_snapshot.json": ("src/cast_freeze_test.py",),
    "src/hour_continue.py": ("src/hour_continue_test.py",),
    "src/hour_continue_test.py": ("src/hour_continue_test.py",),
    "src/catchup_runner.py": ("src/catchup_runner_test.py",),
    "src/catchup_runner_test.py": ("src/catchup_runner_test.py",),
    "src/hourly_spans.py": (
        "src/beamer_attribution_test.py",
        "src/attribution_mode_test.py",
        "src/hourly_spans_test.py",
        "src/script_generate_test.py",
    ),
    "src/hourly_spans_test.py": ("src/hourly_spans_test.py",),
    "src/scriptor_attribution.py": (
        "src/scriptor_attribution_test.py",
        "src/hourly_spans_test.py",
        "src/script_generate_test.py",
    ),
    "src/scriptor_attribution_test.py": ("src/scriptor_attribution_test.py",),
    "src/llm.py": (
        "src/llm_test.py",
        "src/script_generate_test.py",
        "src/hourly_spans_test.py",
        "src/scriptor_attribution_test.py",
    ),
    "src/llm_test.py": ("src/llm_test.py",),
    "src/script_generate.py": ("src/script_generate_test.py", "src/beamer_attribution_test.py", "src/attribution_mode_test.py", "src/hourly_spans_test.py"),
    "src/script_generate_test.py": ("src/script_generate_test.py",),
    "src/movie_images.py": ("src/movie_images_test.py",),
    "src/movie_images_test.py": ("src/movie_images_test.py",),
    "src/arbiter_tts.py": ("src/arbiter_tts_test.py", "src/movie_images_test.py"),
    "src/arbiter_tts_test.py": ("src/arbiter_tts_test.py",),
    "src/audio_synth.py": ("src/audio_synth_test.py", "src/audio_synth_song_test.py", "src/data_recovery_test.py", "src/pronunciation_test.py", "src/pronunciation_audio_test.py", "src/render_headroom_test.py"),
    "src/render_headroom.py": ("src/render_headroom_test.py", "src/audio_synth_test.py"),
    "src/render_headroom_test.py": ("src/render_headroom_test.py",),
    "src/audiobook_cover.py": ("src/audiobook_cover_test.py",),
    "src/audiobook_cover_test.py": ("src/audiobook_cover_test.py",),
    "src/audiobook_library.py": ("src/audiobook_library_test.py", "src/audiobook_request_test.py"),
    "src/audiobook_library_test.py": ("src/audiobook_library_test.py", "src/audiobook_request_test.py"),
    "src/audiobook_request.py": ("src/audiobook_request_test.py", "src/attribution_mode_test.py"),
    "src/audiobook_request_test.py": ("src/audiobook_request_test.py",),
    "src/books_delivery.py": ("src/books_delivery_test.py", "src/audiobook_request_test.py"),
    "src/books_delivery_test.py": ("src/books_delivery_test.py",),
    "src/audio_synth_test.py": ("src/audio_synth_test.py",),
    # sung-song synthesis: plan_chapter's song branch consumes the music cache
    "src/audio_synth_song_test.py": ("src/audio_synth_song_test.py",),
    "src/song_detect.py": ("src/song_detect_test.py", "src/script_generate_test.py"),
    "src/song_detect_test.py": ("src/song_detect_test.py",),
    "src/music_gen.py": ("src/music_gen_test.py", "src/audio_synth_song_test.py", "src/m4b_music_test.py"),
    "src/music_gen_test.py": ("src/music_gen_test.py",),
    "src/m4b_music_test.py": ("src/m4b_music_test.py",),
    "src/breeze_voices.py": ("src/hour_runner_test.py", "src/breeze_voices_test.py", "src/voice_pitch_test.py"),
    "src/kokoro_voices.py": ("src/kokoro_voices_test.py", "src/kokoro_f0_table_test.py", "src/cast_plan_test.py", "src/cast_plan_module_test.py"),
    "src/breeze_voices_test.py": ("src/breeze_voices_test.py",),
    "src/movie_storyboard.py": ("src/movie_storyboard_test.py",),
    "src/movie_storyboard_test.py": ("src/movie_storyboard_test.py",),
    "src/text_ingest.py": ("src/text_ingest_test.py",),
    "src/text_ingest_test.py": ("src/text_ingest_test.py",),
    "src/state_test.py": ("src/state_test.py",),
    "src/character_analysis.py": ("src/character_analysis_test.py", "src/data_recovery_test.py", "src/relationships_test.py"),
    "src/casting_llm.py": ("src/casting_llm_test.py", "src/cast_plan_test.py"),
    "src/casting_llm_test.py": ("src/casting_llm_test.py",),
    "src/voice_assets.py": ("src/voice_assets_test.py", "src/breeze_voices_test.py", "src/voice_clone_test.py", "src/tts_engine_test.py", "src/audio_synth_test.py", "src/hour_runner_test.py", "src/voice_pitch_test.py", "src/pipeline_test.py", "src/movie_resolution_test.py"),
    # its prepared-project fixture is shared by the pipeline and movie suites
    "src/voice_assets_test.py": ("src/voice_assets_test.py", "src/pipeline_test.py", "src/movie_resolution_test.py"),
    "src/voice_clone.py": ("src/voice_clone_test.py", "src/voice_assets_test.py"),
    "src/tts_engine.py": ("src/tts_engine_test.py", "src/voice_assets_test.py", "src/audio_synth_test.py", "src/hour_runner_test.py"),
    "src/state.py": ("src/state_test.py", "src/pipeline_test.py"),
    "src/character_analysis_test.py": ("src/character_analysis_test.py",),
    # audiobook surface: verification, series continuity, and the two pipeline
    # steps they consume. Registered so a change here selects real suites
    # instead of falling back to the whole-repository check.
    "src/audiobook_verify.py": ("src/audiobook_verify_test.py", "src/audiobook_request_test.py"),
    "src/audiobook_verify_test.py": ("src/audiobook_verify_test.py",),
    "src/series_voices.py": ("src/series_voices_test.py", "src/audiobook_request_test.py"),
    "src/series_voices_test.py": ("src/series_voices_test.py",),
    "src/epub_extract.py": ("src/epub_extract_test.py", "src/audiobook_cover_test.py", "src/movie_resolution_test.py"),
    "src/epub_extract_test.py": ("src/epub_extract_test.py",),
    "src/m4b_assemble.py": ("src/m4b_assemble_test.py", "src/audiobook_verify_test.py", "src/m4b_music_test.py", "src/pronunciation_audio_test.py"),
    # the durable narrator voice policy: describes the narrator for the voices
    # step, constrains the cast-plan narrator row, and is consulted per request
    "src/narrator_voice.py": (
        "src/narrator_voice_test.py", "src/voice_description_test.py", "src/cast_plan_test.py",
        "src/series_voices_test.py", "src/audiobook_request_test.py", "src/voice_pitch_test.py",
    ),
    "src/narrator_voice_test.py": ("src/narrator_voice_test.py",),
    # the detached real-synthesis proof is exercised by the policy's own suite
    "src/narrator_voice_proof.py": ("src/narrator_voice_test.py", "src/narrator_voice_proof_test.py"),
    "src/narrator_voice_proof_test.py": ("src/narrator_voice_proof_test.py",),
    "src/beamer_attribution.py": (
        "src/beamer_attribution_test.py",
        "src/attribution_mode_test.py",
        "src/hourly_spans_test.py",
        "src/script_generate_test.py",
    ),
    "src/beamer_attribution_test.py": ("src/beamer_attribution_test.py",),
    "src/attribution_mode.py": (
        "src/attribution_mode_test.py",
        "src/beamer_attribution_test.py",
        "src/hourly_spans_test.py",
        "src/script_generate_test.py",
        "src/audiobook_request_test.py",
    ),
    "src/attribution_mode_test.py": ("src/attribution_mode_test.py",),
    # the shared media-binary resolver every rendering module executes
    "src/media_tools.py": ("src/media_tools_test.py", "src/audio_synth_test.py", "src/m4b_assemble_test.py", "src/audiobook_verify_test.py", "src/audiobook_request_test.py", "src/hour_continue_test.py", "src/movie_assemble_test.py", "src/m4b_music_test.py", "src/music_gen_test.py"),
    "src/media_tools_test.py": ("src/media_tools_test.py",),
    # measured reference-clip pitch vs cast profile, enforced by the Breeze voices step
    "src/voice_pitch.py": ("src/voice_pitch_test.py", "src/breeze_voices_test.py", "src/hour_runner_test.py", "src/voice_assets_test.py", "src/pipeline_test.py", "src/movie_resolution_test.py"),
    # its voiced-clip writer backs the shared prepared-project fixture
    "src/voice_pitch_test.py": ("src/voice_pitch_test.py", "src/voice_assets_test.py", "src/pipeline_test.py", "src/movie_resolution_test.py"),
}


MOVIE_PATHS.update({
    "src/audiobook_cover.py", "src/audiobook_cover_test.py",
    "src/audiobook_library.py", "src/audiobook_library_test.py",
    "src/audiobook_request.py", "src/audiobook_request_test.py",
    "src/audiobook_verify.py", "src/audiobook_verify_test.py",
    "src/series_voices.py", "src/series_voices_test.py", "src/books_delivery.py", "src/books_delivery_test.py",
    "src/epub_extract.py", "src/epub_extract_test.py", "src/m4b_assemble.py",
    "src/voice_description.py", "src/voice_description_test.py", "src/voice_acoustic.py",
    "src/casting_llm.py", "src/casting_llm_test.py", "src/kokoro_f0_table.py", "src/kokoro_f0_table_test.py",
    "src/voice_assets.py", "src/voice_assets_test.py", "src/voice_clone.py", "src/tts_engine.py", "src/state.py", "src/kokoro_voices.py",
    "src/media_tools.py", "src/media_tools_test.py",
    "src/narrator_voice.py", "src/narrator_voice_test.py", "src/narrator_voice_proof.py",
    "src/pronunciation.py", "src/pronunciation_test.py",
    "src/song_detect.py", "src/song_detect_test.py", "src/music_gen.py", "src/music_gen_test.py",
    "src/m4b_music_test.py", "src/audio_synth_song_test.py",
    "src/age_constraints.py", "src/age_constraints_test.py", "src/relationships.py", "src/relationships_test.py",
    "src/role_aliases.py", "src/role_aliases_test.py", "src/cast_plan_age_test.py",
    # series biography + explicit speaking-voice evidence (Feature F)
    "src/series_bio.py", "src/series_bio_test.py", "src/voice_evidence.py", "src/voice_evidence_test.py",
    "src/voice_pitch.py", "src/voice_pitch_test.py",
})

# Song-detector recordings contain only real backend responses; changes re-run their consumer.
for _song_recording in (ROOT / "src/testdata/song-recordings").glob("*.json"):
    MOVIE_PATHS.add(_song_recording.relative_to(ROOT).as_posix())
    IMPACT[_song_recording.relative_to(ROOT).as_posix()] = ("src/song_detect_test.py",)

# Series biography + speaking-voice evidence select their own suites plus the cast consumers.
IMPACT["src/series_bio.py"] = ("src/series_bio_test.py", "src/cast_plan_test.py", "src/character_analysis_test.py")
IMPACT["src/series_bio_test.py"] = ("src/series_bio_test.py",)
IMPACT["src/voice_evidence.py"] = ("src/voice_evidence_test.py", "src/cast_plan_test.py", "src/character_analysis_test.py")
IMPACT["src/voice_evidence_test.py"] = ("src/voice_evidence_test.py",)

# Casting recordings contain only real backend responses; changes re-run their consumers.
for _recording in (ROOT / "src/testdata/casting-recordings").glob("*.json"):
    MOVIE_PATHS.add(_recording.relative_to(ROOT).as_posix())
    IMPACT[_recording.relative_to(ROOT).as_posix()] = ("src/cast_plan_test.py", "src/casting_llm_test.py", "src/voice_description_test.py")

# The captured real production prefix the recovery tests replay; every file of it selects exactly those tests.
for _fixture in sorted((ROOT / "src/testdata/wide_bio_v8_prefix").rglob("*")):
    if _fixture.is_file():
        _name = _fixture.relative_to(ROOT).as_posix()
        MOVIE_PATHS.add(_name)
        IMPACT[_name] = ("src/wide_bio_recovery_test.py",)

# The real noveliser project the importer tests replay.
for _fixture in sorted((ROOT / "src/testdata/noveliser_arrangement").glob("*.json")):
    _name = _fixture.relative_to(ROOT).as_posix()
    MOVIE_PATHS.add(_name)
    IMPACT[_name] = ("src/noveliser_import_test.py",)


# ##################################################################
# select tests
# Union the tests that execute each changed path. Unknown code fails closed
# to the full repository check. A movie-surface file without a finer map keeps
# the full movie set rather than silently shrinking coverage.
def select_tests(paths: list[str], *, ruff_only: bool = False) -> tuple[str, ...] | None:
    code = [path for path in paths if not path.endswith(".md") and not (ruff_only and path == "requirements.txt")]
    tool_tests = ("src/dep_install_test.py", "src/gate_check_test.py") if ruff_only else ()
    if not code:
        return tool_tests or None
    if any(path not in MOVIE_PATHS for path in code):
        return None
    selected: list[str] = list(tool_tests)
    for path in code:
        tests = IMPACT.get(path)
        if tests is None:
            return MOVIE_TESTS
        for test in tests:
            if test not in selected:
                selected.append(test)
    return tuple(selected)


# ##################################################################
# changed paths
# Read the gate candidate against last-green; absent history requires full checks.
def changed_paths(root: Path) -> list[str]:
    result = subprocess.run(
        ["git", "diff", "--name-only", "refs/greenline/last-green", "HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode:
        return []
    return result.stdout.splitlines()


# ##################################################################
# main
# Lint the complete source tree and execute all impact-selected real integrations.
def _run_tests(tests: tuple[str, ...]) -> int:
    grouped: dict[str, list[str]] = {}
    for node in tests:
        grouped.setdefault(node.split("::", 1)[0], []).append(node)
    # One process per file. The files already use private temp dirs, so the
    # wall clock is the slowest file rather than the sum that blew the 180s budget.
    procs = [
        subprocess.Popen([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", *nodes], cwd=ROOT)
        for nodes in grouped.values()
    ]
    rc = 0
    for proc in procs:
        code = proc.wait()
        if code:
            rc = code
    return rc


# ##################################################################
# exact lint-only dependency impact
# Runtime dependency changes still require the full repository check. Only a
# changed Ruff constraint with every other requirement identical takes the
# real full-source lint plus dependency-install/gate contracts.
def only_ruff_changed(before: str, after: str) -> bool:
    def rows(text: str) -> list[str]:
        return [line.partition("#")[0].strip() for line in text.splitlines() if line.partition("#")[0].strip()]

    old, new = rows(before), rows(after)
    def is_ruff(line: str) -> bool:
        return bool(re.match(r"^ruff(?:$|[<=>!~;\[])", line, re.IGNORECASE))
    old_ruff, new_ruff = [line for line in old if is_ruff(line)], [line for line in new if is_ruff(line)]
    return len(old_ruff) == len(new_ruff) == 1 and old_ruff != new_ruff and [line for line in old if not is_ruff(line)] == [line for line in new if not is_ruff(line)]


def ruff_only_requirements_change(root: Path) -> bool:
    previous = subprocess.run(["git", "show", "refs/greenline/last-green:requirements.txt"], cwd=root, capture_output=True, text=True, check=False)
    current = root / "requirements.txt"
    return previous.returncode == 0 and current.is_file() and only_ruff_changed(previous.stdout, current.read_text(encoding="utf-8"))


def main() -> int:
    paths = changed_paths(ROOT)
    tests = select_tests(paths, ruff_only="requirements.txt" in paths and ruff_only_requirements_change(ROOT))
    if tests is None:
        return subprocess.call(["dazpycheck"], cwd=ROOT)
    lint = subprocess.Popen([str(ROOT / "run"), "lint"], cwd=ROOT)
    test_rc = _run_tests(tests)
    lint_rc = lint.wait()
    return lint_rc or test_rc


# ##################################################################
# wait for json
# Restart returns before the inspect server binds. Retry until the deadline
# so a 2s startup is not a false deploy failure. Callers own the deadline:
# a standalone health probe must stay under five seconds.
def wait_for_json(url: str, deadline_s: float) -> tuple[int, object]:
    deadline = time.monotonic() + deadline_s
    last = "no response"
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return 1, last
        try:
            with urllib.request.urlopen(url, timeout=min(0.5, remaining)) as resp:
                return 0, json.loads(resp.read())
        except (OSError, urllib.error.URLError, json.JSONDecodeError, ValueError) as exc:
            last = str(exc)
        leftover = deadline - time.monotonic()
        if leftover <= 0:
            return 1, last
        time.sleep(min(0.25, leftover))


if __name__ == "__main__":
    raise SystemExit(main())
