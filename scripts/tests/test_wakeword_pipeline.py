#!/usr/bin/env python3
"""Unit tests for scripts/wakeword_pipeline.py (no training environment needed)."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
import wave
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "wakeword_pipeline.py"
MODULE_NAME = "wakeword_pipeline_under_test"
SPEC = importlib.util.spec_from_file_location(MODULE_NAME, SCRIPT_PATH)
if SPEC is None or SPEC.loader is None:  # pragma: no cover - importlib invariant
    raise RuntimeError(f"cannot import {SCRIPT_PATH}")
pipeline = importlib.util.module_from_spec(SPEC)
sys.modules[MODULE_NAME] = pipeline
SPEC.loader.exec_module(pipeline)


def make_clip(path: Path, seconds: float = 1.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(16_000)
        writer.writeframes(b"\x00\x00" * int(seconds * 16_000))


class ArgumentValidationTests(unittest.TestCase):
    def test_defaults(self) -> None:
        arguments = pipeline.parse_arguments([])
        self.assertEqual(arguments.positives, 3)
        self.assertEqual(arguments.negatives, 2)
        self.assertEqual(arguments.max_rounds, 5)
        self.assertEqual(arguments.threshold, 0.5)

    def test_positive_count_must_be_positive(self) -> None:
        with self.assertRaises(SystemExit):
            pipeline.parse_arguments(["--positives", "0"])

    def test_max_rounds_must_be_positive(self) -> None:
        with self.assertRaises(SystemExit):
            pipeline.parse_arguments(["--max-rounds", "0"])


class RecordingHelperTests(unittest.TestCase):
    def test_ffmpeg_argv_is_16k_mono_s16le(self) -> None:
        argv = pipeline.build_ffmpeg_argv(":1")
        self.assertEqual(argv[0], "ffmpeg")
        self.assertEqual(argv[argv.index("-i") + 1], ":1")
        self.assertEqual(argv[argv.index("-ar") + 1], "16000")
        self.assertIn("s16le", argv)

    def test_next_index(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary) / "positive"
            directory.mkdir()
            self.assertEqual(pipeline.next_index(directory), 1)
            for name in ("positive_1.wav", "positive_3.wav"):
                (directory / name).write_bytes(b"\x00" * 44)
            self.assertEqual(pipeline.next_index(directory), 4)

    def test_negative_prompts_are_non_empty(self) -> None:
        self.assertGreaterEqual(len(pipeline.NEGATIVE_READING_PROMPTS), 4)
        for prompt in pipeline.NEGATIVE_READING_PROMPTS:
            self.assertTrue(isinstance(prompt, str) and prompt.strip())


class SyntheticNegativeTests(unittest.TestCase):
    def test_writes_valid_16k_mono_wav(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            for kind in ("silence", "noise", "hum", "rustle"):
                path = Path(temporary) / f"{kind}.wav"
                pipeline.write_synthetic_negative(path, kind)
                with wave.open(str(path), "rb") as reader:
                    self.assertEqual(reader.getframerate(), 16_000)
                    self.assertEqual(reader.getnchannels(), 1)
                    self.assertAlmostEqual(reader.getnframes() / 16_000, 2.0, places=2)

    def test_unknown_kind_raises(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(pipeline.PipelineError):
                pipeline.write_synthetic_negative(Path(temporary) / "x.wav", "bogus")


class PrepareTrainingDirTests(unittest.TestCase):
    def test_copies_clips_and_appends_synthetic_negatives(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data_dir = root / "data"
            for index in (1, 2, 3):
                make_clip(data_dir / "positive" / f"positive_{index}.wav")
            for index in (1, 2):
                make_clip(data_dir / "negative" / f"negative_{index}.wav")
            prepared = pipeline.prepare_training_dir(data_dir, root / "staging", augment=True)
            positives = sorted((prepared / "positive").glob("*.wav"))
            negatives = sorted((prepared / "negative").glob("*.wav"))
            self.assertEqual(len(positives), 3)
            self.assertEqual(negatives[0].name, "negative_1.wav")
            self.assertEqual(len(negatives), 2 + len(pipeline.SYNTHETIC_NEGATIVES))

    def test_missing_data_fails_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data_dir = root / "data"
            make_clip(data_dir / "positive" / "positive_1.wav")  # negative is missing
            with self.assertRaises(pipeline.PipelineError):
                pipeline.prepare_training_dir(data_dir, root / "staging", augment=True)


class ComputeMetricsTests(unittest.TestCase):
    def test_passes_when_all_conditions_met(self) -> None:
        metrics = pipeline.compute_metrics(
            {"p1": 0.9, "p2": 0.8}, {"n1": 0.2}, silence_score=0.3,
            threshold=0.5, min_margin=0.1,
        )
        self.assertTrue(metrics["pass"])
        self.assertTrue(metrics["recall_ok"])
        self.assertTrue(metrics["false_positive_ok"])
        self.assertTrue(metrics["margin_ok"])
        self.assertTrue(metrics["silence_ok"])

    def test_fails_on_false_activation(self) -> None:
        metrics = pipeline.compute_metrics(
            {"p1": 0.9}, {"n1": 0.7}, silence_score=0.1, threshold=0.5, min_margin=0.1
        )
        self.assertFalse(metrics["pass"])
        self.assertFalse(metrics["false_positive_ok"])

    def test_fails_on_missed_positive(self) -> None:
        metrics = pipeline.compute_metrics(
            {"p1": 0.4}, {"n1": 0.1}, silence_score=0.1, threshold=0.5, min_margin=0.1
        )
        self.assertFalse(metrics["pass"])
        self.assertFalse(metrics["recall_ok"])


class FeatureModelCheckTests(unittest.TestCase):
    def test_missing_feature_models_fail_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaises(pipeline.PipelineError) as context:
                pipeline.feature_models_from_dir(Path(temporary))
            self.assertIn("melspectrogram.onnx", str(context.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)
