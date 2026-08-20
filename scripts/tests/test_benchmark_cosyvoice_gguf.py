#!/usr/bin/env python3
"""Unit tests for scripts/benchmark_cosyvoice_gguf.py (no model or binary needed)."""

from __future__ import annotations

import importlib.util
import io
import socket
import sys
import tempfile
import unittest
import wave
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "benchmark_cosyvoice_gguf.py"
MODULE_NAME = "benchmark_cosyvoice_gguf_under_test"
SPEC = importlib.util.spec_from_file_location(MODULE_NAME, SCRIPT_PATH)
if SPEC is None or SPEC.loader is None:  # pragma: no cover - importlib invariant
    raise RuntimeError(f"cannot import {SCRIPT_PATH}")
benchmark = importlib.util.module_from_spec(SPEC)
sys.modules[MODULE_NAME] = benchmark
SPEC.loader.exec_module(benchmark)


def make_wav(seconds: float, sample_rate: int = 24000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
        writer.writeframes(b"\x00\x00" * int(seconds * sample_rate))
    return buffer.getvalue()


class WavDurationTests(unittest.TestCase):
    def test_parses_mono_16bit_wav(self) -> None:
        self.assertAlmostEqual(
            benchmark.parse_wav_duration(make_wav(2.5, 24000)), 2.5, places=4
        )

    def test_parses_other_sample_rate(self) -> None:
        self.assertAlmostEqual(
            benchmark.parse_wav_duration(make_wav(1.0, 16000)), 1.0, places=4
        )

    def test_rejects_non_wav(self) -> None:
        with self.assertRaises(benchmark.BenchmarkError):
            benchmark.parse_wav_duration(b"NOTRIFF-data")


class FreePortTests(unittest.TestCase):
    def test_returns_bindable_port(self) -> None:
        port = benchmark.free_port()
        self.assertIsInstance(port, int)
        self.assertTrue(1 <= port <= 65535)
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            probe.bind(("127.0.0.1", port))
        finally:
            probe.close()


class ArgumentValidationTests(unittest.TestCase):
    def test_rounds_must_be_positive(self) -> None:
        with self.assertRaises(SystemExit):
            benchmark.parse_arguments(["--rounds", "0"])

    def test_rtf_threshold_must_be_positive(self) -> None:
        with self.assertRaises(SystemExit):
            benchmark.parse_arguments(["--rtf-threshold", "0"])


class MainFailureTests(unittest.TestCase):
    def test_missing_model_files_fail_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            empty_dir = Path(temporary) / "empty"
            empty_dir.mkdir()
            with self.assertRaises(benchmark.BenchmarkError) as context:
                benchmark.main([
                    "--model-dir", str(empty_dir),
                    "--rounds", "1",
                ])
            self.assertIn("GGUF 不存在", str(context.exception))

    def test_missing_crispasr_binary_fails_cleanly(self) -> None:
        with self.assertRaises(benchmark.BenchmarkError) as context:
            benchmark.main([
                "--crispasr", "/nonexistent/crispasr",
                "--rounds", "1",
            ])
        self.assertIn("crispasr 二进制不存在", str(context.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)
