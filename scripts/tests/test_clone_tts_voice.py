#!/usr/bin/env python3
"""Unit tests for scripts/clone_tts_voice.py (no network, no HuggingFace needed)."""

from __future__ import annotations

import base64
import importlib.util
import io
import shutil
import sys
import tempfile
import unittest
import wave
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "clone_tts_voice.py"
MODULE_NAME = "clone_tts_voice_under_test"
SPEC = importlib.util.spec_from_file_location(MODULE_NAME, SCRIPT_PATH)
if SPEC is None or SPEC.loader is None:  # pragma: no cover - importlib invariant
    raise RuntimeError(f"cannot import {SCRIPT_PATH}")
clone = importlib.util.module_from_spec(SPEC)
sys.modules[MODULE_NAME] = clone
SPEC.loader.exec_module(clone)


def make_wav(seconds: float, sample_rate: int = 16_000, channels: int = 1) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(channels)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
        writer.writeframes(b"\x00\x00" * channels * int(seconds * sample_rate))
    return buffer.getvalue()


def write_wav(path: Path, seconds: float = 3.0, sample_rate: int = 16_000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(make_wav(seconds, sample_rate))
    return path


def make_voices_dir() -> Path:
    temporary = tempfile.mkdtemp(prefix="clone-test-")
    voices = Path(temporary) / "voices"
    voices.mkdir(mode=0o700)
    return voices


class VoiceIdValidationTests(unittest.TestCase):
    def test_accepts_safe_ids(self) -> None:
        for value in ("my-voice", "tts-scdufsc", "voice.2", "A_1", "a"):
            self.assertTrue(clone.is_safe_voice_id(value), value)

    def test_rejects_unsafe_ids(self) -> None:
        for value in ("", "a" * 65, "has space", "has/ slash", "..", ".hidden",
                      "con", "CON", "nul", "com1", "ends."):
            self.assertFalse(clone.is_safe_voice_id(value), value)

    def test_require_voice_id_raises(self) -> None:
        with self.assertRaises(clone.CloneError):
            clone.require_voice_id("con")
        self.assertEqual(clone.require_voice_id("my-voice"), "my-voice")


class SanitizeDatasetIdTests(unittest.TestCase):
    def test_takes_last_segment(self) -> None:
        self.assertEqual(clone.sanitize_dataset_id("MatrixStudio/TTS-SCDuFSC"), "tts-scdufsc")

    def test_cleans_punctuation(self) -> None:
        self.assertTrue(clone.is_safe_voice_id(clone.sanitize_dataset_id("Org/My.Dataset!@#")))
        self.assertTrue(clone.is_safe_voice_id(clone.sanitize_dataset_id("NoSlash123")))


class PromptTextValidationTests(unittest.TestCase):
    def test_empty_rejected(self) -> None:
        with self.assertRaises(clone.CloneError):
            clone.validate_prompt_text("   ")

    def test_control_characters_rejected(self) -> None:
        with self.assertRaises(clone.CloneError):
            clone.validate_prompt_text("坏\x00字符")

    def test_accepts_chinese(self) -> None:
        self.assertEqual(clone.validate_prompt_text("  今天天气很好。  "), "今天天气很好。")

    def test_size_limits(self) -> None:
        with self.assertRaises(clone.CloneError):
            clone.validate_prompt_text("好" * (clone.MAX_PROMPT_CODE_POINTS + 1))


class ParseWavTests(unittest.TestCase):
    def test_parses_canonical_wav(self) -> None:
        info = clone.parse_wav_bytes(make_wav(3.0, 16_000), "WAV")
        self.assertEqual(info["sampleRate"], 16_000)
        self.assertEqual(info["channels"], 1)
        self.assertEqual(info["bitsPerSample"], 16)
        self.assertAlmostEqual(info["durationSeconds"], 3.0, places=3)

    def test_rejects_non_riff(self) -> None:
        with self.assertRaises(clone.CloneError):
            clone.parse_wav_bytes(b"NOTRIFF-data", "WAV")

    def test_rejects_low_sample_rate(self) -> None:
        with self.assertRaises(clone.CloneError):
            clone.parse_wav_bytes(make_wav(3.0, 8_000), "WAV")

    def test_rejects_short_duration(self) -> None:
        with self.assertRaises(clone.CloneError):
            clone.parse_wav_bytes(make_wav(1.0, 16_000), "WAV")

    def test_duration_not_enforced_for_probing(self) -> None:
        info = clone.parse_wav_bytes(
            make_wav(1.0, 16_000), "WAV", enforce_duration=False, enforce_min_rate=False
        )
        self.assertAlmostEqual(info["durationSeconds"], 1.0, places=3)

    def test_probe_audio_uses_wav_header(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = write_wav(Path(temporary) / "clip.wav", seconds=2.0)
            duration, rate = clone.probe_audio(path)
            self.assertAlmostEqual(duration, 2.0, places=3)
            self.assertEqual(rate, 16_000)


class ColumnDiscoveryTests(unittest.TestCase):
    FEATURES = [
        {"name": "audio", "type": {"_type": "Audio", "dtype": "string"}},
        {"name": "text", "type": {"_type": "Value", "dtype": "string"}},
        {"name": "speaker", "type": {"_type": "Value", "dtype": "string"}},
        {"name": "duration", "type": {"_type": "Value", "dtype": "float64"}},
    ]

    def test_discovers_audio_text_speaker_duration(self) -> None:
        columns = clone.discover_columns(self.FEATURES, require_speaker=False)
        self.assertEqual(columns["audio"], "audio")
        self.assertEqual(columns["text"], "text")
        self.assertEqual(columns["speaker"], "speaker")
        self.assertEqual(columns["duration"], "duration")

    def test_falls_back_to_name_candidates(self) -> None:
        features = [
            {"name": "wav", "type": "string"},
            {"name": "transcription", "type": "string"},
        ]
        columns = clone.discover_columns(features, require_speaker=False)
        self.assertEqual(columns["audio"], "wav")
        self.assertEqual(columns["text"], "transcription")

    def test_missing_audio_column_raises(self) -> None:
        features = [{"name": "text", "type": "string"}]
        with self.assertRaises(clone.CloneError):
            clone.discover_columns(features, require_speaker=False)

    def test_missing_text_column_raises(self) -> None:
        features = [{"name": "audio", "type": {"_type": "Audio"}}]
        with self.assertRaises(clone.CloneError):
            clone.discover_columns(features, require_speaker=False)

    def test_missing_speaker_column_raises_when_required(self) -> None:
        with self.assertRaises(clone.CloneError):
            clone.discover_columns(self.FEATURES[:-2], require_speaker=True)


class CellHelpersTests(unittest.TestCase):
    def test_extract_text(self) -> None:
        self.assertEqual(clone.extract_text("  你好  "), "你好")
        self.assertEqual(clone.extract_text({"text": "你好"}), "你好")
        self.assertEqual(clone.extract_text({"label": "你好"}), "你好")
        self.assertIsNone(clone.extract_text(None))
        self.assertIsNone(clone.extract_text({"other": 1}))

    def test_row_speaker(self) -> None:
        self.assertEqual(clone.row_speaker("spk_01"), "spk_01")
        self.assertEqual(clone.row_speaker({"speaker": "spk_01"}), "spk_01")
        self.assertIsNone(clone.row_speaker(None))

    def test_duration_hint(self) -> None:
        self.assertEqual(clone.duration_hint(4.5, "duration"), 4.5)
        self.assertEqual(clone.duration_hint(4500, "duration_ms"), 4.5)
        self.assertIsNone(clone.duration_hint("4.5", "duration"))
        self.assertIsNone(clone.duration_hint(-1, "duration"))


class ArgumentValidationTests(unittest.TestCase):
    def test_dataset_mode_defaults(self) -> None:
        args = clone.parse_arguments(["--consent"])
        self.assertEqual(args.dataset, "MatrixStudio/TTS-SCDuFSC")
        self.assertIsNone(args.voice_id)
        self.assertEqual(args.min_duration, 3.0)
        self.assertEqual(args.max_duration, 30.0)

    def test_reference_mode_requires_prompt_text(self) -> None:
        with self.assertRaises(SystemExit):
            clone.parse_arguments(["--consent", "--reference-wav", "/x.wav"])

    def test_prompt_text_requires_dash(self) -> None:
        with self.assertRaises(SystemExit):
            clone.parse_arguments(
                ["--consent", "--reference-wav", "/x.wav", "--prompt-text", "not-dash"]
            )

    def test_consent_required(self) -> None:
        with self.assertRaises(SystemExit):
            clone.parse_arguments([])

    def test_delete_requires_consent_and_voice_id(self) -> None:
        with self.assertRaises(SystemExit):
            clone.parse_arguments(["--delete", "--voice-id", "x"])
        args = clone.parse_arguments(["--delete", "--consent", "--voice-id", "x"])
        self.assertTrue(args.delete)

    def test_duration_range_validated(self) -> None:
        with self.assertRaises(SystemExit):
            clone.parse_arguments(["--consent", "--min-duration", "0"])
        with self.assertRaises(SystemExit):
            clone.parse_arguments(["--consent", "--min-duration", "10", "--max-duration", "5"])

    def test_list_alone(self) -> None:
        args = clone.parse_arguments(["--list"])
        self.assertTrue(args.list)


class ProfileLifecycleTests(unittest.TestCase):
    def setUp(self) -> None:
        self.voices = make_voices_dir()
        clone.initialize_voices_root(self.voices)
        self.wav = write_wav(Path(tempfile.mkdtemp()) / "prompt.wav", seconds=4.0)

    def test_create_activates_profile(self) -> None:
        profile_dir = clone.create_profile(
            self.voices, "test-voice", self.wav, "今天天气很好。",
            {"kind": "test"}, consented_at="2026-08-20T00:00:00.000Z",
        )
        self.assertTrue((profile_dir / "prompt.wav").is_file())
        self.assertTrue((profile_dir / "prompt.txt").is_file())
        self.assertTrue((profile_dir / "profile.json").is_file())
        clone.validate_profile(profile_dir, "test-voice")
        active = clone.read_active_marker(self.voices)
        self.assertEqual(active["voiceId"], "test-voice")
        with open(profile_dir / "prompt.txt", encoding="utf-8") as handle:
            self.assertEqual(handle.read().strip(), "今天天气很好。")

    def test_create_rejects_existing_profile(self) -> None:
        clone.create_profile(
            self.voices, "dup", self.wav, "文本A", {"kind": "test"},
            consented_at="2026-08-20T00:00:00.000Z",
        )
        with self.assertRaises(clone.CloneError):
            clone.create_profile(
                self.voices, "dup", self.wav, "文本B", {"kind": "test"},
                consented_at="2026-08-20T00:00:00.000Z",
            )

    def test_delete_removes_profile_and_active(self) -> None:
        clone.create_profile(
            self.voices, "gone", self.wav, "文本", {"kind": "test"},
            consented_at="2026-08-20T00:00:00.000Z",
        )
        result = clone.delete_profile(self.voices, "gone")
        self.assertTrue(result["activeRemoved"])
        self.assertFalse((self.voices / "profiles" / "gone").exists())
        self.assertIsNone(clone.read_active_marker(self.voices))

    def test_delete_non_active_profile_keeps_marker(self) -> None:
        clone.create_profile(
            self.voices, "keep", self.wav, "文本A", {"kind": "test"},
            consented_at="2026-08-20T00:00:00.000Z",
        )
        clone.create_profile(
            self.voices, "drop", self.wav, "文本B", {"kind": "test"},
            consented_at="2026-08-20T00:00:00.000Z",
        )
        # Switch the active marker back to keep, making drop a non-active profile
        clone.write_atomic_json(self.voices / "active.json", {
            "schemaVersion": 1, "voiceId": "keep",
        })
        result = clone.delete_profile(self.voices, "drop")
        self.assertFalse(result["activeRemoved"])
        self.assertEqual(clone.read_active_marker(self.voices)["voiceId"], "keep")

    def test_delete_missing_profile_raises(self) -> None:
        with self.assertRaises(clone.CloneError):
            clone.delete_profile(self.voices, "nope")

    def test_validate_profile_rejects_extra_file(self) -> None:
        profile_dir = clone.create_profile(
            self.voices, "extra", self.wav, "文本", {"kind": "test"},
            consented_at="2026-08-20T00:00:00.000Z",
        )
        (profile_dir / "stray.txt").write_text("x")
        with self.assertRaises(clone.CloneError):
            clone.validate_profile(profile_dir, "extra")

    def test_initialize_root_rejects_unknown_entries(self) -> None:
        (self.voices / "stray").write_text("x")
        with self.assertRaises(clone.CloneError):
            clone.initialize_voices_root(self.voices)


class PreparePromptWavTests(unittest.TestCase):
    def test_canonical_wav_copied_as_is(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = write_wav(root / "in.wav", seconds=3.5)
            target = root / "out.wav"
            info = clone.prepare_prompt_wav(source, target, "参考 WAV")
            self.assertTrue(clone.is_canonical_prompt_wav(info))
            self.assertEqual(source.read_bytes(), target.read_bytes())

    @unittest.skipUnless(shutil.which("ffmpeg"), "requires system ffmpeg")
    def test_48k_wav_converted_to_16k_mono(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = write_wav(root / "in48.wav", seconds=3.5, sample_rate=48_000)
            target = root / "out.wav"
            info = clone.prepare_prompt_wav(source, target, "参考 WAV")
            self.assertTrue(clone.is_canonical_prompt_wav(info))
            self.assertEqual(info["sampleRate"], 16_000)
            self.assertEqual(info["channels"], 1)


class FetchRowAudioTests(unittest.TestCase):
    def test_list_of_dicts_uses_signed_src_url(self) -> None:
        original = clone.http_bytes
        captured: list[str] = []

        def fake_http_bytes(url: str, max_bytes: int, label: str, timeout_s: float = 60.0) -> bytes:
            captured.append(url)
            return b"RIFF-data"

        clone.http_bytes = fake_http_bytes
        try:
            data = clone.fetch_row_audio(
                "d", "c", "s", 0, "audio",
                [{"src": "https://datasets-server.huggingface.co/cached-assets/x.wav", "type": "audio/wav"}],
            )
        finally:
            clone.http_bytes = original
        self.assertEqual(data, b"RIFF-data")
        self.assertEqual(len(captured), 1)
        self.assertIn("cached-assets", captured[0])

    def test_dict_bytes_decoded(self) -> None:
        data = clone.fetch_row_audio(
            "d", "c", "s", 0, "audio",
            {"bytes": base64.b64encode(b"hello").decode("ascii")},
        )
        self.assertEqual(data, b"hello")

    def test_plain_url_string(self) -> None:
        original = clone.http_bytes
        clone.http_bytes = lambda url, max_bytes, label, timeout_s=60.0: b"x"
        try:
            data = clone.fetch_row_audio("d", "c", "s", 0, "audio", "https://example.com/a.wav")
        finally:
            clone.http_bytes = original
        self.assertEqual(data, b"x")

    def test_audio_endpoint_fallback_failure_raises(self) -> None:
        original = clone.http_bytes
        clone.http_bytes = lambda url, max_bytes, label, timeout_s=60.0: (_ for _ in ()).throw(
            clone.CloneError("HTTP 404")
        )
        try:
            with self.assertRaises(clone.AudioFetchError):
                clone.fetch_row_audio("d", "c", "s", 0, "audio", None)
        finally:
            clone.http_bytes = original


class ListProfilesTests(unittest.TestCase):
    def test_lists_profile_with_duration(self) -> None:
        voices = make_voices_dir()
        clone.initialize_voices_root(voices)
        wav = write_wav(Path(tempfile.mkdtemp()) / "prompt.wav", seconds=4.0)
        clone.create_profile(
            voices, "abc", wav, "文本", {"kind": "test"},
            consented_at="2026-08-20T00:00:00.000Z",
        )
        profiles = clone.list_profiles(voices)
        self.assertEqual(len(profiles), 1)
        self.assertEqual(profiles[0]["voiceId"], "abc")
        self.assertTrue(profiles[0]["active"])
        self.assertAlmostEqual(profiles[0]["durationSeconds"], 4.0, places=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
