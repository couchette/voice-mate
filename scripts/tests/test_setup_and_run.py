#!/usr/bin/env python3
"""Unit tests for scripts/setup_and_run.py (no network, no downloads)."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "setup_and_run.py"
MODULE_NAME = "setup_and_run_under_test"
SPEC = importlib.util.spec_from_file_location(MODULE_NAME, SCRIPT_PATH)
if SPEC is None or SPEC.loader is None:  # pragma: no cover - importlib invariant
    raise RuntimeError(f"cannot import {SCRIPT_PATH}")
setup = importlib.util.module_from_spec(SPEC)
sys.modules[MODULE_NAME] = setup
SPEC.loader.exec_module(setup)


class LoadEnvTests(unittest.TestCase):
    def test_parses_keys_quotes_and_comments(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            env_path = Path(temporary) / ".env"
            env_path.write_text(
                "# comment\n"
                "DEEPSEEK_API_KEY=sk-abc\n"
                'QUOTED="value with space"\n'
                "EMPTY=\n"
                "  NO_EQUALS_LINE  \n",
                encoding="utf-8",
            )
            env = setup.load_env(env_path)
            self.assertEqual(env["DEEPSEEK_API_KEY"], "sk-abc")
            self.assertEqual(env["QUOTED"], "value with space")
            self.assertNotIn("NO_EQUALS_LINE", env)

    def test_missing_env_returns_empty(self) -> None:
        self.assertEqual(setup.load_env(Path("/nonexistent/.env")), {})


class HumanSizeTests(unittest.TestCase):
    def test_units(self) -> None:
        self.assertEqual(setup.human_size(500), "500 B")
        self.assertIn("KB", setup.human_size(1024))
        self.assertIn("MB", setup.human_size(1024 * 1024))
        self.assertIn("GB", setup.human_size(1024 ** 3))


class SttReadyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="stt-test-"))
        self.original_marker = setup.STT_MARKER
        self.original_dir = setup.STT_DIR
        setup.STT_DIR = self.tmp
        setup.STT_MARKER = self.tmp / ".stt-ready.json"

    def tearDown(self) -> None:
        setup.STT_MARKER = self.original_marker
        setup.STT_DIR = self.original_dir

    def write_marker(self, server: str, model: str) -> None:
        (self.tmp / ".stt-ready.json").write_text(json.dumps({
            "schemaVersion": 3,
            "model": {"name": model},
            "whisperServer": server,
        }), encoding="utf-8")

    def test_missing_marker_not_ready(self) -> None:
        ok, detail = setup.stt_ready()
        self.assertFalse(ok)
        self.assertIn(".stt-ready.json", detail)

    def test_ready_with_existing_files(self) -> None:
        (self.tmp / "ggml-small-q5_1.bin").write_bytes(b"\x00" * 10)
        self.write_marker("/opt/homebrew/bin/whisper-server", "ggml-small-q5_1.bin")
        ok, detail = setup.stt_ready()
        self.assertTrue(ok)
        self.assertIn("whisper-server", detail)

    def test_missing_model_not_ready(self) -> None:
        self.write_marker("/opt/homebrew/bin/whisper-server", "ggml-missing.bin")
        ok, _ = setup.stt_ready()
        self.assertFalse(ok)

    def test_broken_json_not_ready(self) -> None:
        (self.tmp / ".stt-ready.json").write_text("{not json", encoding="utf-8")
        ok, _ = setup.stt_ready()
        self.assertFalse(ok)


class ActiveProfileTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="voice-test-"))
        self.original = setup.VOICES_DIR
        setup.VOICES_DIR = self.tmp

    def tearDown(self) -> None:
        setup.VOICES_DIR = self.original

    def test_no_voices_dir_not_ready(self) -> None:
        ok, _ = setup.active_profile_ready()
        self.assertFalse(ok)

    def test_ready_with_complete_profile(self) -> None:
        profile = self.tmp / "profiles" / "tts-scdufsc"
        profile.mkdir(parents=True)
        (profile / "prompt.wav").write_bytes(b"RIFF")
        (profile / "prompt.txt").write_text("今天天气很好。", encoding="utf-8")
        (self.tmp / "active.json").write_text(
            json.dumps({"schemaVersion": 1, "voiceId": "tts-scdufsc"}), encoding="utf-8"
        )
        ok, detail = setup.active_profile_ready()
        self.assertTrue(ok)
        self.assertEqual(detail, "tts-scdufsc")

    def test_incomplete_profile_not_ready(self) -> None:
        profile = self.tmp / "profiles" / "x"
        profile.mkdir(parents=True)
        (profile / "prompt.wav").write_bytes(b"RIFF")
        (self.tmp / "active.json").write_text(
            json.dumps({"schemaVersion": 1, "voiceId": "x"}), encoding="utf-8"
        )
        ok, _ = setup.active_profile_ready()
        self.assertFalse(ok)


class WakewordReadyTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="ww-test-"))
        self.original = setup.WAKEWORD_MODELS_DIR
        setup.WAKEWORD_MODELS_DIR = self.tmp

    def tearDown(self) -> None:
        setup.WAKEWORD_MODELS_DIR = self.original

    def test_missing_not_ready(self) -> None:
        ok, _ = setup.wakeword_ready()
        self.assertFalse(ok)

    def test_ready_with_models(self) -> None:
        (self.tmp / "wakeword_model.onnx").write_bytes(b"x")
        (self.tmp / "melspectrogram.onnx").write_bytes(b"x")
        ok, _ = setup.wakeword_ready()
        self.assertTrue(ok)


class ArgumentTests(unittest.TestCase):
    def test_defaults(self) -> None:
        args = setup.parse_arguments([])
        self.assertEqual(args.wake_phrase, "小澜")
        self.assertEqual(args.voice_id, "tts-scdufsc")
        self.assertEqual(args.stt_model, "ggml-small-q5_1.bin")
        self.assertFalse(args.check)
        self.assertFalse(args.no_run)
        self.assertFalse(args.force_clone)

    def test_flags(self) -> None:
        args = setup.parse_arguments([
            "--check", "--force-clone", "--skip-tts", "--wake-phrase", "你好",
            "--stt-model", "ggml-base.bin",
        ])
        self.assertTrue(args.check)
        self.assertTrue(args.force_clone)
        self.assertTrue(args.skip_tts)
        self.assertEqual(args.wake_phrase, "你好")
        self.assertEqual(args.stt_model, "ggml-base.bin")


class TtsGgufsTests(unittest.TestCase):
    def test_downloads_only_missing_or_wrong_size(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="gguf-test-"))
        original_dir, original_manifest, original_download = (
            setup.TTS_GGUF_DIR, setup.fetch_tts_manifest, setup.download_to,
        )
        downloaded: list[str] = []
        manifest = {name: 1000 for name in setup.TTS_REQUIRED_GGUFS}

        setup.TTS_GGUF_DIR = tmp
        setup.fetch_tts_manifest = lambda: dict(manifest)

        def fake_download(url: str, dest: Path, label: str, expected_size: int | None = None) -> None:
            downloaded.append(dest.name)
            dest.write_bytes(b"\x00" * (expected_size or 1000))

        setup.download_to = fake_download

        try:
            # Files that already exist with the correct size should not be re-downloaded
            existing = tmp / setup.TTS_REQUIRED_GGUFS[0]
            existing.write_bytes(b"\x00" * 1000)
            # Files with a mismatched size should be re-downloaded
            wrong = tmp / setup.TTS_REQUIRED_GGUFS[1]
            wrong.write_bytes(b"\x00" * 10)

            setup.ensure_tts_ggufs()

            for name in setup.TTS_REQUIRED_GGUFS:
                self.assertEqual((tmp / name).stat().st_size, 1000, name)
            self.assertNotIn(setup.TTS_REQUIRED_GGUFS[0], downloaded)  # correct size → not downloaded
            self.assertIn(setup.TTS_REQUIRED_GGUFS[1], downloaded)     # wrong size → re-downloaded
            self.assertEqual(len(downloaded), len(setup.TTS_REQUIRED_GGUFS) - 1)
        finally:
            setup.TTS_GGUF_DIR = original_dir
            setup.fetch_tts_manifest = original_manifest
            setup.download_to = original_download

    def test_manifest_fetch_failure_keeps_existing_files(self) -> None:
        tmp = Path(tempfile.mkdtemp(prefix="gguf-test2-"))
        original_dir, original_manifest = setup.TTS_GGUF_DIR, setup.fetch_tts_manifest
        setup.TTS_GGUF_DIR = tmp
        setup.fetch_tts_manifest = lambda: {}
        try:
            # With an empty manifest (fetch failure), existing files are treated as
            # "present is OK" and no download is triggered
            for name in setup.TTS_REQUIRED_GGUFS:
                (tmp / name).write_bytes(b"\x00" * 100)
            setup.ensure_tts_ggufs()
            for name in setup.TTS_REQUIRED_GGUFS:
                self.assertTrue((tmp / name).is_file(), name)
        finally:
            setup.TTS_GGUF_DIR = original_dir
            setup.fetch_tts_manifest = original_manifest


if __name__ == "__main__":
    unittest.main(verbosity=2)
