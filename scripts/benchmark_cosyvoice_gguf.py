#!/usr/bin/env python3
"""CrispASR CosyVoice3 GGUF TTS latency benchmark.

Uses the same methodology as ``cosyvoice_tts_example.py --benchmark`` (the
PyTorch worker version): the model is preloaded during initialization
(finished by the time the server starts), and only synthesis latency is
measured per request. RTF = synthesis time / audio duration, and a median
RTF at or below the threshold (default 1.0) counts as an acceptable range.

Keeps the model resident via ``crispasr --server``, then calls the
OpenAI-compatible POST /v1/audio/speech endpoint, timing each round and
parsing the duration of the returned WAV. Uses only the Python standard
library.
"""

from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
import wave

APP_ROOT = Path(__file__).resolve().parent.parent
GGUF_DIR = APP_ROOT / ".cache" / "models" / "tts"
DEFAULT_CRISPASR = GGUF_DIR / "bin" / "crispasr-macos" / "crispasr"
DEFAULT_MODEL_DIR = GGUF_DIR / "cstr-cosyvoice3-0.5b-2512-GGUF"
DEFAULT_WORK_DIR = GGUF_DIR / "work"
DEFAULT_TEXT = "今天天气很好，我们一起出去散步吧。"
DEFAULT_ROUNDS = 5
DEFAULT_RTF_THRESHOLD = 1.0
SERVER_READY_TIMEOUT_S = 5 * 60.0
REQUEST_TIMEOUT_S = 10 * 60.0

ENV_PREFIX = "CRISPASR_COSYVOICE3_"


class BenchmarkError(RuntimeError):
    """User-facing benchmark error."""


def median(values: list[float]) -> float:
    return statistics.median(values)


def parse_wav_duration(payload: bytes) -> float:
    if not payload.startswith(b"RIFF") or payload[8:12] != b"WAVE":
        raise BenchmarkError("服务端返回的不是合法 WAV 数据")
    with wave.open(io.BytesIO(payload), "rb") as reader:
        frames = reader.getnframes()
        rate = reader.getframerate()
    if rate <= 0:
        raise BenchmarkError("服务端返回的 WAV 采样率无效")
    return frames / rate


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_healthy(port: int, process: subprocess.Popen[str], timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise BenchmarkError(
                "crispasr server 提前退出，请检查模型文件与后端参数是否匹配。"
            )
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/health", timeout=1.0
            ) as response:
                if response.status == 200:
                    return
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(0.5)
    raise BenchmarkError(f"crispasr server 未在 {timeout_s:.0f}s 内就绪。")


def synthesize_once(
    port: int, text: str, return_payload: bool = False
) -> tuple[float, float] | tuple[float, float, bytes]:
    """POST /v1/audio/speech and return (synthesis time s, audio duration s[, WAV bytes])."""
    started = time.monotonic()
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/audio/speech",
        data=json.dumps({"input": text}).encode("utf-8"),
        method="POST",
    )
    request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as response:
            payload = response.read()
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")[:300]
        raise BenchmarkError(f"TTS HTTP {error.code}: {detail}") from error
    except urllib.error.URLError as error:
        raise BenchmarkError(f"无法连接 crispasr server: {error.reason}") from error
    elapsed = time.monotonic() - started
    duration = parse_wav_duration(payload)
    if return_payload:
        return elapsed, duration, payload
    return elapsed, duration


def parse_arguments(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="benchmark_cosyvoice_gguf.py",
        description="CrispASR CosyVoice3 GGUF TTS 延迟基准（RTF 口径与 PyTorch 版一致）。",
    )
    parser.add_argument("--crispasr", default=str(DEFAULT_CRISPASR), help="crispasr 二进制路径")
    parser.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR), help="GGUF 模型目录")
    parser.add_argument("--llm", default="cosyvoice3-llm-q4_k.gguf", help="LLM GGUF 文件名")
    parser.add_argument("--flow", default="cosyvoice3-flow-q8_0.gguf", help="Flow GGUF 文件名")
    parser.add_argument("--hift", default="cosyvoice3-hift-f16.gguf", help="HiFT GGUF 文件名")
    parser.add_argument("--voices", default="cosyvoice3-voices.gguf", help="内置音色库 GGUF 文件名")
    parser.add_argument("--backend", default="cosyvoice3-tts", help="后端（cosyvoice3-tts / cosyvoice3-tts-rl）")
    parser.add_argument("--voice", default="zero_shot", help="默认音色名（如 zero_shot / fleurs-zh）")
    parser.add_argument("--text", default=DEFAULT_TEXT, help="基准文本")
    parser.add_argument("--rounds", type=int, default=DEFAULT_ROUNDS, help=f"基准轮数（默认 {DEFAULT_ROUNDS}）")
    parser.add_argument("--rtf-threshold", type=float, default=DEFAULT_RTF_THRESHOLD, help=f"合理区间阈值（默认 {DEFAULT_RTF_THRESHOLD}）")
    parser.add_argument("--workdir", default=str(DEFAULT_WORK_DIR), help="日志与临时输出目录")
    arguments = parser.parse_args(argv)
    if arguments.rounds < 1:
        parser.error("--rounds 必须 >= 1")
    if arguments.rtf_threshold <= 0:
        parser.error("--rtf-threshold 必须 > 0")
    return arguments


def main(argv: list[str] | None = None) -> int:
    arguments = parse_arguments(argv if argv is not None else sys.argv[1:])
    crispasr = Path(arguments.crispasr)
    model_dir = Path(arguments.model_dir)
    files = {
        "llm": model_dir / arguments.llm,
        "flow": model_dir / arguments.flow,
        "hift": model_dir / arguments.hift,
        "voices": model_dir / arguments.voices,
    }
    for label, path in files.items():
        if not path.is_file():
            raise BenchmarkError(f"{label} GGUF 不存在: {path}")
    if not crispasr.is_file():
        raise BenchmarkError(f"crispasr 二进制不存在: {crispasr}")
    work_dir = Path(arguments.workdir)
    work_dir.mkdir(parents=True, exist_ok=True)
    log_path = work_dir / f"crispasr-{arguments.backend}-{arguments.llm}.log"

    port = free_port()
    environment = os.environ.copy()
    environment[f"{ENV_PREFIX}HIFT_PATH"] = str(files["hift"])
    environment[f"{ENV_PREFIX}VOICES_PATH"] = str(files["voices"])
    environment["CRISPASR_SUPPRESS_ENV_DEPRECATION"] = "1"
    server_argv = [
        str(crispasr),
        "--server",
        "--backend", arguments.backend,
        "-m", str(files["llm"]),
        "--codec-model", str(files["flow"]),
        "--voice", arguments.voice,
        "--i-have-rights",
        "--no-spoken-disclaimer",
        "--no-watermark",
        "--accept-marking-responsibility",
        "--host", "127.0.0.1",
        "--port", str(port),
    ]
    init_started = time.monotonic()
    with open(log_path, "w", encoding="utf-8") as log_handle:
        process = subprocess.Popen(
            server_argv,
            env=environment,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
    try:
        wait_healthy(port, process, SERVER_READY_TIMEOUT_S)
        init_elapsed = time.monotonic() - init_started
        print(
            f"[benchmark-gguf] 模型预加载（crispasr server 初始化，"
            f"含 Metal 内核编译与模型加载）: {init_elapsed:.1f}s"
        )
        print(f"[benchmark-gguf] 后端={arguments.backend} 组合: "
              f"{arguments.llm} + {arguments.flow} + {arguments.hift} + {arguments.voices}")

        warmup_latency, warmup_duration = synthesize_once(port, arguments.text)
        print(
            f"[benchmark-gguf] 预热 1 次（不计入统计）: {warmup_latency:.2f}s "
            f"(音频 {warmup_duration:.1f}s)"
        )

        latencies: list[float] = []
        rtfs: list[float] = []
        for index in range(1, arguments.rounds + 1):
            latency, duration = synthesize_once(port, arguments.text)
            rtf = latency / duration if duration > 0 else float("inf")
            latencies.append(latency)
            rtfs.append(rtf)
            print(
                f"[benchmark-gguf] round {index}/{arguments.rounds}: "
                f"{latency:.2f}s (音频 {duration:.1f}s, RTF {rtf:.2f})"
            )

        median_rtf = median(rtfs)
        median_latency = median(latencies)
        print(
            f"[benchmark-gguf] 延迟 min/median/max: "
            f"{min(latencies):.2f}s / {median_latency:.2f}s / {max(latencies):.2f}s"
        )
        speedup = 1.0 / median_rtf if median_rtf > 0 else float("inf")
        print(
            f"[benchmark-gguf] 中位 RTF（合成耗时/音频时长）: {median_rtf:.2f}"
            f"（快于实时 {speedup:.1f} 倍）"
        )
        if median_rtf <= arguments.rtf_threshold:
            print(
                f"[benchmark-gguf] 判定: OK（中位 RTF {median_rtf:.2f} "
                f"≤ 阈值 {arguments.rtf_threshold:.2f}，延迟在合理区间）"
            )
            return 0
        print(
            f"[benchmark-gguf] 判定: 延迟不在合理区间（中位 RTF {median_rtf:.2f} "
            f"> 阈值 {arguments.rtf_threshold:.2f}）。",
            file=sys.stderr,
        )
        return 1
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=8.0)
            except subprocess.TimeoutExpired:
                process.kill()
                try:
                    process.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass


if __name__ == "__main__":
    try:
        sys.exit(main())
    except BenchmarkError as error:
        print(f"错误: {error}", file=sys.stderr)
        sys.exit(2)
