#!/usr/bin/env python3
"""AI Chat voice companion — pure-Python terminal edition.

Wake word (openWakeWord) → local Whisper recognition → DeepSeek reply → CrispASR
(CosyVoice3 GGUF, Metal-accelerated) local synthesis → playback.

This program depends on no third-party Python packages (standard library only). It
starts whisper-server / crispasr TTS server / openWakeWord sidecar directly via
subprocess; microphone capture uses the system ffmpeg (avfoundation), playback uses
macOS's built-in afplay.

Configuration is read from the .env file at the project root:
  DEEPSEEK_API_KEY         Required. DeepSeek platform API key (Base URL and model are hard-coded in this script).
  AI_CHAT_SYSTEM_PROMPT    Optional. LLM system prompt (single line); uses the built-in default when unset.
  AI_CHAT_ACKNOWLEDGEMENTS Optional. Wake acknowledgement phrases, with support for multiple entries and weights (JSON array or comma-separated).
  AI_CHAT_STT_PORT         Optional, defaults to 8080
  AI_CHAT_MIC_DEVICE       Optional, ffmpeg avfoundation audio device, defaults to ":0"
  AI_CHAT_WAKEWORD_OFF     Optional; when set to 1, skip the wake-word gate and enter listening directly (diagnostics)
"""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import queue
import secrets
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
import argparse
import asyncio
import contextlib
import hmac
import math
import random
import re
import stat
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence

APP_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = APP_ROOT / ".cache"

# ---- TTS (CrispASR CosyVoice3 GGUF) paths ----
# AI_CHAT_TTS_DIR / AI_CHAT_TTS_VOICES_DIR override the TTS model directory / voice directory (see docs/COSYVOICE.md)
TTS_DIR = Path(os.environ.get("AI_CHAT_TTS_DIR") or CACHE_DIR / "models" / "tts")
TTS_GGUF_DIR = TTS_DIR
TTS_MODEL_DIR = TTS_GGUF_DIR / "cstr-cosyvoice3-0.5b-2512-GGUF"
TTS_CRISPASR = TTS_GGUF_DIR / "bin" / "crispasr-macos" / "crispasr"
TTS_LLM_FILE = "cosyvoice3-llm-q4_k.gguf"
TTS_FLOW_FILE = "cosyvoice3-flow-q8_0.gguf"
TTS_SAMPLE_RATE = 24_000
TTS_SERVER_READY_TIMEOUT_S = 5 * 60.0

# ---- Wake-word models (dedicated directory, placed manually by the user) ----
WAKEWORD_MODELS_DIR = CACHE_DIR / "models" / "wakeword"
WAKEWORD_PYTHON_ENV = "AI_CHAT_WAKEWORD_PYTHON"
DEFAULT_WAKEWORD_PYTHON = CACHE_DIR / "wakeword-runtime" / "venv" / "bin" / "python"
WAKE_MODEL_CANDIDATES = ("wakeword_model.onnx", "wakeword_model.tflite")
WAKEWORD_FEATURE_MODELS = ("melspectrogram", "embedding_model")
WAKEWORD_VAD = "silero_vad.onnx"
WAKEWORD_VERIFIER = "verifier.pkl"

# ---- Service defaults ----
STT_HOST = "127.0.0.1"
STT_DEFAULT_PORT = 8080
STT_REQUEST_PATH = "/v1/audio"
STT_INFERENCE_PATH = "/transcriptions"
STT_LANGUAGE = "zh"
STT_API_MODEL = "whisper-1"

# ---- DeepSeek LLM config (hard-coded; .env only needs DEEPSEEK_API_KEY) ----
DEEPSEEK_BASE_URL = "https://api.deepseek.com/v1"
DEEPSEEK_MODEL = "deepseek-chat"

# ---- LLM system prompt (AI_CHAT_SYSTEM_PROMPT can override via .env) ----
SYSTEM_PROMPT_ENV = "AI_CHAT_SYSTEM_PROMPT"
DEFAULT_SYSTEM_PROMPT = (
    "你是一个运行在用户电脑上的中文语音助手，名叫 AI Chat。"
    "回答要自然、口语化、简洁，适合直接朗读，不要使用 Markdown 或表情符号。"
)

# ---- Wake acknowledgement phrases (AI_CHAT_ACKNOWLEDGEMENTS configures entries and weights) ----
ACKNOWLEDGEMENTS_ENV = "AI_CHAT_ACKNOWLEDGEMENTS"
DEFAULT_ACKNOWLEDGEMENTS = ("我在",)

WAKE_SAMPLE_RATE = 16_000
WAKE_FRAME_SAMPLES = 1_280
WAKE_FRAME_BYTES = WAKE_FRAME_SAMPLES * 2

CONVERSATION_SILENCE_MS = 5_000  # max wait for valid speech while listening
MAX_SEGMENT_SECONDS = 20.0  # longest continuous speech (VAD active); force-submit after this
ACK_TIMEOUT_MS = 10_000
WORKER_MODE_TIMEOUT_MS = 3_000
ASSISTANT_COOLDOWN_MS = 300

MIN_SEGMENT_SAMPLES = WAKE_SAMPLE_RATE // 2  # require at least 0.5 seconds of speech before submitting

# Simple energy-based VAD used when wake-word gating is off (AI_CHAT_WAKEWORD_OFF=1)
ENERGY_VAD_THRESHOLD = 500.0  # RMS threshold (16-bit full scale 32768)
ENERGY_VAD_ACTIVE_FRAMES = 2  # consecutive frames before speech is considered started
ENERGY_VAD_INACTIVE_FRAMES = 12  # consecutive frames before the speech segment ends (about 1 second)


class AssistantError(RuntimeError):
    """Human-readable main-program error."""


def load_env(env_path: Path) -> dict[str, str]:
    """Read .env (KEY=VALUE, with # comments and quoting supported)."""
    result: dict[str, str] = {}
    if not env_path.exists():
        return result
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if key:
            result[key] = value
    return result


def env_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() not in {"", "0", "false", "no", "off"}


def parse_acknowledgements(raw: str | None) -> list[tuple[str, float]]:
    """Parse the wake acknowledgement configuration (AI_CHAT_ACKNOWLEDGEMENTS).

    Two formats are supported:
      - JSON array: ["我在", "在呢"] (equal probability), or
        [{"text": "我在", "weight": 3}, {"text": "在呢", "weight": 1}] (weighted)
      - Comma-separated string: "我在,在呢,嗯" (equal probability)
    Falls back to the default acknowledgement ["我在"] when unset, malformed, or all-empty.
    """
    default = [(text, 1.0) for text in DEFAULT_ACKNOWLEDGEMENTS]
    if not raw:
        return default
    raw = raw.strip()
    if raw.startswith("["):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, list):
            items: list[tuple[str, float]] = []
            for entry in parsed:
                if isinstance(entry, str) and entry.strip():
                    items.append((entry.strip(), 1.0))
                elif isinstance(entry, dict):
                    text = entry.get("text")
                    weight = entry.get("weight", 1.0)
                    if (isinstance(text, str) and text.strip()
                            and isinstance(weight, (int, float))
                            and not isinstance(weight, bool)
                            and weight > 0):
                        items.append((text.strip(), float(weight)))
            if items:
                return items
        # Starts with [ but failed to parse or has no valid entries: do not split on commas, fall back to default
        return default
    parts = [part.strip().strip("'\"") for part in raw.split(",") if part.strip()]
    if parts:
        return [(part, 1.0) for part in parts]
    return default


def pick_acknowledgement(items: Sequence[tuple[str, float]]) -> str:
    """Pick one acknowledgement at random, weighted by the configured weights."""
    texts = [text for text, _ in items]
    weights = [weight for _, weight in items]
    return random.choices(texts, weights=weights, k=1)[0]


# ---- Runtime lookup ----

def require_file(path: Path, label: str) -> Path:
    if not path.is_file():
        raise AssistantError(f"{label} 不存在: {path}（请按提示手动准备：STT 见 .cache/stt/.stt-ready.json 说明；TTS 模型放 .cache/models/tts；唤醒词用 scripts/wakeword_pipeline.py 训练或手动放 .cache/models/wakeword）")
    return path


def locate_stt(marker_dir: Path) -> tuple[str, str]:
    marker = require_file(marker_dir / ".stt-ready.json", "STT setup marker")
    parsed = json.loads(marker.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        raise AssistantError("STT setup marker 不是有效 JSON 对象。")
    whisper_server = parsed.get("whisperServer")
    model_name = (parsed.get("model") or {}).get("name")
    if not isinstance(whisper_server, str) or not whisper_server:
        raise AssistantError("STT setup marker 缺少 whisperServer 字段。")
    if not isinstance(model_name, str) or not model_name:
        raise AssistantError("STT setup marker 缺少 model.name 字段。")
    executable = Path(whisper_server)
    model_path = marker_dir / model_name
    require_file(executable, "whisper-server")
    require_file(model_path, "STT 模型")
    return str(executable), str(model_path)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((STT_HOST, 0))
        return int(sock.getsockname()[1])


def locate_tts() -> dict[str, str]:
    """Locate the CrispASR (CosyVoice3 GGUF) runtime and the currently active voice profile (fail closed)."""
    require_file(TTS_CRISPASR, "crispasr 二进制")
    companions = {
        "LLM": TTS_LLM_FILE,
        "Flow": TTS_FLOW_FILE,
        "HiFT": "cosyvoice3-hift-f16.gguf",
        "S3Tokenizer": "cosyvoice3-s3tok-f16.gguf",
        "CAMPPlus": "cosyvoice3-campplus-f16.gguf",
    }
    for label, filename in companions.items():
        path = TTS_MODEL_DIR / filename
        if not path.is_file():
            raise AssistantError(
                f"CosyVoice GGUF 模型 {label} 不存在: {path}（请把 TTS 模型放入 .cache/models/tts）"
            )

    voices_dir = Path(os.environ.get("AI_CHAT_TTS_VOICES_DIR") or TTS_DIR / "voices")
    active = require_file(voices_dir / "active.json", "CosyVoice active voice marker")
    active_parsed = json.loads(active.read_text(encoding="utf-8"))
    voice_id = active_parsed.get("voiceId")
    if not isinstance(voice_id, str) or not voice_id:
        raise AssistantError(
            "CosyVoice active voice marker 缺少 voiceId 字段。"
            "请先用 clone_tts_voice.py 克隆并激活一个音色 profile。"
        )
    profile_dir = voices_dir / "profiles" / voice_id
    prompt_wav = require_file(profile_dir / "prompt.wav", "CosyVoice 参考音频")
    prompt_text = require_file(profile_dir / "prompt.txt", "CosyVoice 参考文本")
    return {
        "crispasr": str(TTS_CRISPASR),
        "llm": str(TTS_MODEL_DIR / TTS_LLM_FILE),
        "flow": str(TTS_MODEL_DIR / TTS_FLOW_FILE),
        "voice_id": voice_id,
        "prompt_wav": str(prompt_wav),
        "prompt_text_file": str(prompt_text),
    }


def ensure_wakeword_runtime_venv(venv_python: Path) -> None:
    """Ensure the sidecar runtime environment exists (venv + openwakeword/websockets, no version pinning)."""
    if not venv_python.is_file():
        print(f"创建 sidecar 运行环境 {venv_python.parent} …")
        subprocess.run([sys.executable, "-m", "venv", str(venv_python.parent)], check=True)
        subprocess.run(
            [str(venv_python), "-m", "pip", "install", "--disable-pip-version-check",
             "openwakeword", "websockets", "ai-edge-litert", "onnxruntime", "scipy"],
            check=True,
        )


def locate_wakeword() -> dict[str, object] | None:
    """Read the dedicated wake-word model directory (placed manually by the user; no manifest/version check)."""
    root = WAKEWORD_MODELS_DIR
    wake_model: Path | None = None
    for name in WAKE_MODEL_CANDIDATES:
        candidate = root / name
        if candidate.is_file():
            wake_model = candidate
            break
    if wake_model is None:
        return None
    extension = "onnx" if wake_model.suffix.lower() == ".onnx" else "tflite"
    resolved_models: dict[str, str] = {}
    for role, basename in (
        ("wakeword", wake_model.name),
        ("melspec", f"melspectrogram.{extension}"),
        ("embedding", f"embedding_model.{extension}"),
        ("vad", WAKEWORD_VAD),
    ):
        path = root / basename
        require_file(path, f"唤醒词模型 {role}")
        resolved_models[role] = str(path)
    custom_verifier: str | None = None
    verifier_path = root / WAKEWORD_VERIFIER
    if verifier_path.is_file():
        custom_verifier = str(verifier_path)
    python_executable = os.environ.get(WAKEWORD_PYTHON_ENV) or str(DEFAULT_WAKEWORD_PYTHON)
    return {
        "python_executable": python_executable,
        "models": resolved_models,
        "custom_verifier": custom_verifier,
        "custom_verifier_threshold": 0.3,
    }


# ---- Subprocess service management ----

class ManagedProcess:
    def __init__(self, label: str, argv: list[str], *, cwd: str | None = None, env: dict[str, str] | None = None,
                 stdin: subprocess.PIPE = subprocess.PIPE, log_path: str | None = None) -> None:
        self.label = label
        self.argv = argv
        self.cwd = cwd
        self.env = env
        self.process: subprocess.Popen[str] | None = None
        self.stdin_mode = stdin
        self.log_path = log_path
        self._log_handle = None

    def start(self) -> None:
        env = os.environ.copy()
        if self.env:
            env.update(self.env)
        if self.log_path:
            self._log_handle = open(self.log_path, "a", encoding="utf-8")
        self.process = subprocess.Popen(
            self.argv,
            cwd=self.cwd,
            env=env,
            stdin=self.stdin_mode,
            stdout=self._log_handle if self._log_handle is not None else subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

    def read_line(self, timeout_s: float = 600.0) -> str:
        assert self.process is not None and self.process.stdout is not None
        import select
        fd = self.process.stdout.fileno()
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            ready, _, _ = select.select([fd], [], [], 0.2)
            if fd in ready:
                line = self.process.stdout.readline()
                if line:
                    return line.rstrip("\n")
            if self.process.poll() is not None:
                raise AssistantError(f"{self.label} 提前退出。")
        raise AssistantError(f"{self.label} 等待就绪超时（{timeout_s}s）。")

    def stop(self, graceful_timeout_s: float = 8.0) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=graceful_timeout_s)
            except subprocess.TimeoutExpired:
                self.process.kill()
                try:
                    self.process.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass
        if self._log_handle is not None:
            self._log_handle.close()
            self._log_handle = None


# ---- Minimal RFC 6455 WebSocket client ----

class MinimalWebSocket:
    """Minimal WebSocket client for the wake-word sidecar (text/binary frames)."""

    def __init__(self, host: str, port: int, path: str, token: str, timeout_s: float = 10.0) -> None:
        self.host = host
        self.port = port
        self.path = path
        self.token = token
        self.timeout_s = timeout_s
        self.sock: socket.socket | None = None

    def connect(self) -> None:
        sock = socket.create_connection((self.host, self.port), timeout=self.timeout_s)
        key = base64.b64encode(secrets.token_bytes(16)).decode("ascii")
        request = (
            f"GET {self.path} HTTP/1.1\r\n"
            f"Host: {self.host}:{self.port}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            "Origin: null\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            "Sec-WebSocket-Version: 13\r\n"
            "\r\n"
        )
        sock.sendall(request.encode("ascii"))
        response = bytearray()
        while b"\r\n\r\n" not in response:
            chunk = sock.recv(4096)
            if not chunk:
                raise AssistantError("WebSocket 握手失败：连接被关闭。")
            response.extend(chunk)
            if len(response) > 64 * 1024:
                raise AssistantError("WebSocket 握手响应过大。")
        head, _, rest = bytes(response).partition(b"\r\n\r\n")
        status_line = head.split(b"\r\n", 1)[0]
        if b" 101 " not in status_line:
            raise AssistantError(f"WebSocket 握手被拒绝：{status_line.decode('ascii', 'replace')}")
        self.sock = sock
        self._pending = rest

    def _read_exact(self, count: int) -> bytes:
        assert self.sock is not None
        data = bytearray()
        if self._pending:
            take = min(count, len(self._pending))
            data.extend(self._pending[:take])
            self._pending = self._pending[take:]
        while len(data) < count:
            chunk = self.sock.recv(count - len(data))
            if not chunk:
                raise AssistantError("WebSocket 连接被关闭。")
            data.extend(chunk)
        return bytes(data)

    def send_frame(self, payload: bytes, opcode: int) -> None:
        assert self.sock is not None
        mask = secrets.token_bytes(4)
        header = bytearray([0x80 | opcode])
        length = len(payload)
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack(">H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack(">Q", length))
        header.extend(mask)
        masked = bytes(byte ^ mask[i % 4] for i, byte in enumerate(payload))
        self.sock.sendall(bytes(header) + masked)

    def send_text(self, text: str) -> None:
        self.send_frame(text.encode("utf-8"), 0x1)

    def send_binary(self, payload: bytes) -> None:
        self.send_frame(payload, 0x2)

    def recv_message(self, timeout_s: float | None = None) -> bytes:
        assert self.sock is not None
        self.sock.settimeout(timeout_s if timeout_s is not None else self.timeout_s)
        fragments: list[bytes] = []
        final_opcode: int | None = None
        while True:
            first_two = self._read_exact(2)
            fin = bool(first_two[0] & 0x80)
            opcode = first_two[0] & 0x0F
            masked = bool(first_two[1] & 0x80)
            length = first_two[1] & 0x7F
            if length == 126:
                length = struct.unpack(">H", self._read_exact(2))[0]
            elif length == 127:
                length = struct.unpack(">Q", self._read_exact(8))[0]
            mask_key = self._read_exact(4) if masked else None
            payload = self._read_exact(length)
            if mask_key:
                payload = bytes(byte ^ mask_key[i % 4] for i, byte in enumerate(payload))
            if opcode == 0x8:  # close
                raise AssistantError("WebSocket 连接被对端关闭。")
            if opcode == 0x9:  # ping
                self.send_frame(payload, 0xA)
                continue
            if opcode == 0xA:  # pong
                continue
            if opcode in (0x1, 0x2):
                final_opcode = opcode
            fragments.append(payload)
            if fin:
                return b"".join(fragments) if final_opcode is not None else b""

    def close(self) -> None:
        if self.sock is not None:
            try:
                self.send_frame(b"", 0x8)
            except OSError:
                pass
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None


# ---- HTTP client (standard library) ----

def http_post_json(url: str, headers: dict[str, str], body: dict[str, object],
                   timeout_s: float = 300.0) -> dict[str, object]:
    data = json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=data, method="POST")
    request.add_header("Content-Type", "application/json")
    for key, value in headers.items():
        request.add_header(key, value)
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            raw = response.read()
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")[:500]
        raise AssistantError(f"HTTP {error.code} {url}: {detail}") from error
    except urllib.error.URLError as error:
        raise AssistantError(f"无法连接 {url}: {error.reason}") from error
    parsed = json.loads(raw.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise AssistantError(f"{url} 返回了非 JSON 对象。")
    return parsed


def http_post_audio(url: str, headers: dict[str, str], wav_bytes: bytes,
                    filename: str, form_fields: dict[str, str], timeout_s: float = 300.0) -> dict[str, object]:
    boundary = f"----ai-chat-{secrets.token_hex(8)}"
    parts: list[bytes] = []
    for key, value in form_fields.items():
        parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{key}\"\r\n\r\n{value}\r\n".encode("utf-8"))
    parts.append(
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\n"
        "Content-Type: audio/wav\r\n\r\n".encode("utf-8")
        + wav_bytes
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    data = b"".join(parts)
    request = urllib.request.Request(url, data=data, method="POST")
    request.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
    for key, value in headers.items():
        request.add_header(key, value)
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            raw = response.read()
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", "replace")[:500]
        raise AssistantError(f"HTTP {error.code} {url}: {detail}") from error
    except urllib.error.URLError as error:
        raise AssistantError(f"无法连接 {url}: {error.reason}") from error
    parsed = json.loads(raw.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise AssistantError(f"{url} 返回了非 JSON 对象。")
    return parsed


def make_wav(pcm: bytes, sample_rate: int) -> bytes:
    output = tempfile.SpooledTemporaryFile(max_size=32 * 1024 * 1024)
    with wave.open(output, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
        writer.writeframes(pcm)
    output.seek(0)
    return output.read()


# ---- Audio I/O (ffmpeg capture / afplay playback) ----

class MicrophoneReader:
    """Capture 16kHz mono s16le PCM via ffmpeg avfoundation."""

    def __init__(self, device: str) -> None:
        self.device = device
        self.process: subprocess.Popen[bytes] | None = None

    def start(self) -> None:
        self.process = subprocess.Popen(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "avfoundation",
             "-i", self.device, "-ar", str(WAKE_SAMPLE_RATE), "-ac", "1",
             "-f", "s16le", "-"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
        )

    def read_frame(self) -> bytes | None:
        assert self.process is not None and self.process.stdout is not None
        raw = self.process.stdout.read(WAKE_FRAME_BYTES)
        if not raw:
            return None
        while len(raw) < WAKE_FRAME_BYTES:
            chunk = self.process.stdout.read(WAKE_FRAME_BYTES - len(raw))
            if not chunk:
                return None
            raw += chunk
        return raw

    def drain(self) -> None:
        """Discard all audio currently buffered in the pipe (residual self-voice / ambient noise after playback).

        While the main thread is blocked on afplay/network requests it does not read the microphone,
        yet ffmpeg keeps writing to the pipe; those backlogged frames would be fed to VAD/STT as
        "user input" once reading resumes — e.g. the acknowledgement "我在" gets picked up again
        and enters the LLM. This method drains the buffer before listening resumes.
        """
        if self.process is None or self.process.stdout is None:
            return
        import select
        stdout = self.process.stdout
        while True:
            ready, _, _ = select.select([stdout], [], [], 0)
            if not ready:
                return
            chunk = stdout.read(65536)
            if not chunk:
                return

    def stop(self) -> None:
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                self.process.kill()


def frame_energy(frame: bytes) -> tuple[bool, float]:
    """Return (whether above the voice threshold, RMS). Input is a 16-bit LE PCM frame."""
    if not frame or len(frame) % 2 != 0:
        return False, 0.0
    count = len(frame) // 2
    total = 0.0
    for index in range(count):
        sample = struct.unpack_from("<h", frame, index * 2)[0]
        total += float(sample * sample)
    rms = (total / count) ** 0.5 if count else 0.0
    return rms >= ENERGY_VAD_THRESHOLD, rms


SENTENCE_END_RE = re.compile(r"(?<=[。！？；!?;])(?![。！？；!?;])")


def split_sentences(text: str) -> list[str]:
    """Split text into sentences at sentence-ending punctuation (。！？；!?;), keeping the punctuation at the end of each sentence; consecutive punctuation counts as a single ending.

    Does not split on decimal points / ellipses and similar cases (the English period "." does not participate in splitting).
    """
    text = text.strip()
    if not text:
        return []
    parts = SENTENCE_END_RE.split(text)
    sentences = [part.strip() for part in parts if part.strip()]
    return sentences if sentences else [text]


def play_wav(wav_bytes: bytes) -> None:
    fd, temp_path = tempfile.mkstemp(suffix=".wav")
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(wav_bytes)
        subprocess.run(["afplay", temp_path], check=True, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL)
    finally:
        try:
            os.unlink(temp_path)
        except OSError:
            pass


# ---- Service orchestration ----

class VoiceAssistant:
    def __init__(self, env: dict[str, str]) -> None:
        self.env = env
        self.stt_proc: ManagedProcess | None = None
        self.tts_proc: ManagedProcess | None = None
        self.wake_proc: ManagedProcess | None = None
        self.mic: MicrophoneReader | None = None
        self.ws: MinimalWebSocket | None = None
        self.stt_port = int(env.get("AI_CHAT_STT_PORT") or STT_DEFAULT_PORT)
        self.stt_endpoint = f"http://{STT_HOST}:{self.stt_port}{STT_REQUEST_PATH}{STT_INFERENCE_PATH}"
        self.tts_endpoint: str | None = None
        self.tts_sample_rate: int | None = TTS_SAMPLE_RATE
        self.tts_voice: str = ""
        self.wake_port: int | None = None
        self.wake_token = secrets.token_urlsafe(32)
        self.wake_available = False
        self.wake_enabled = not env_bool(env.get("AI_CHAT_WAKEWORD_OFF"))
        self.mic_device = env.get("AI_CHAT_MIC_DEVICE") or ":0"
        self.deepseek_key = (env.get("DEEPSEEK_API_KEY") or "").strip()
        # Base URL and model are hard-coded in this script (.env only keeps DEEPSEEK_API_KEY)
        self.deepseek_base = DEEPSEEK_BASE_URL
        self.deepseek_model = DEEPSEEK_MODEL
        self.acknowledgements = parse_acknowledgements(env.get(ACKNOWLEDGEMENTS_ENV))
        self.history: list[dict[str, str]] = []
        raw_prompt = (env.get(SYSTEM_PROMPT_ENV) or "").strip()
        self.system_prompt = raw_prompt or DEFAULT_SYSTEM_PROMPT

    # ---- Startup ----

    def start_services(self) -> None:
        stt_exe, stt_model = locate_stt(CACHE_DIR / "stt")
        self.stt_proc = ManagedProcess("STT (whisper-server)", [
            stt_exe, "-m", stt_model,
            "--host", STT_HOST, "--port", str(self.stt_port),
            "--request-path", STT_REQUEST_PATH,
            "--inference-path", STT_INFERENCE_PATH,
            "-l", STT_LANGUAGE,
        ])
        self.stt_proc.start()
        self._wait_port(STT_HOST, self.stt_port, 60.0, "STT")

        tts = locate_tts()
        transcript = Path(tts["prompt_text_file"]).read_text(encoding="utf-8")  # verbatim script, not printed
        tts_port = free_port()
        self.tts_proc = ManagedProcess("TTS (CrispASR CosyVoice3 GGUF)", [
            tts["crispasr"],
            "--server",
            "--backend", "cosyvoice3-tts",
            "-m", tts["llm"],
            "--codec-model", tts["flow"],
            "--voice", tts["prompt_wav"],
            "--ref-text", transcript,
            "--i-have-rights",
            "--no-spoken-disclaimer",
            "--no-watermark",
            "--accept-marking-responsibility",
            "--host", STT_HOST,
            "--port", str(tts_port),
        ], log_path=str(TTS_DIR / "work" / "crispasr-assistant.log"))
        self.tts_proc.start()
        self._wait_tts_ready(tts_port)
        self.tts_endpoint = f"http://{STT_HOST}:{tts_port}/v1/audio/speech"
        self.tts_voice = tts["voice_id"]

        wakeword = locate_wakeword()
        if wakeword is not None and self.wake_enabled:
            ensure_wakeword_runtime_venv(Path(wakeword["python_executable"]))
            args = [
                wakeword["python_executable"],
                "scripts/voice_assistant.py", "--sidecar",
                "--host", STT_HOST, "--port", "0",
                "--token", self.wake_token,
            ]
            for name in ("wakeword", "melspec", "embedding", "vad"):
                flag = "--wake-model" if name == "wakeword" else f"--{name}-model"
                args += [flag, wakeword["models"][name]]
            if wakeword.get("custom_verifier"):
                args += [
                    "--custom-verifier", wakeword["custom_verifier"],
                    "--custom-verifier-threshold", str(wakeword["custom_verifier_threshold"]),
                ]
            self.wake_proc = ManagedProcess("唤醒 (openWakeWord)", args, cwd=str(APP_ROOT))
            self.wake_proc.start()
            ready_line = self.wake_proc.read_line(180.0)
            ready = json.loads(ready_line)
            if ready.get("type") == "ready":
                self.wake_port = int(ready["port"])
                self.wake_available = True
            else:
                raise AssistantError(f"openWakeWord 返回异常就绪消息: {ready_line}")
        else:
            print("[voice-assistant] 未找到 openWakeWord runtime 或已禁用唤醒门控，跳过唤醒检测。")

    def _wait_port(self, host: str, port: int, timeout_s: float, label: str) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self.stt_proc and self.stt_proc.process and self.stt_proc.process.poll() is not None \
                    and label == "STT":
                raise AssistantError("STT (whisper-server) 启动后提前退出。")
            try:
                with socket.create_connection((host, port), timeout=0.5):
                    return
            except OSError:
                time.sleep(0.25)
        raise AssistantError(f"{label} 未在 {timeout_s}s 内监听 {host}:{port}。")

    def _wait_tts_ready(self, port: int) -> None:
        deadline = time.monotonic() + TTS_SERVER_READY_TIMEOUT_S
        while time.monotonic() < deadline:
            if self.tts_proc and self.tts_proc.process and self.tts_proc.process.poll() is not None:
                raise AssistantError("TTS (crispasr) 启动后提前退出（请检查 .cache/models/tts/work/crispasr-assistant.log）。")
            try:
                with urllib.request.urlopen(
                    f"http://{STT_HOST}:{port}/health", timeout=1.0
                ) as response:
                    if response.status == 200:
                        return
            except (urllib.error.URLError, OSError):
                pass
            time.sleep(0.5)
        raise AssistantError(f"TTS (crispasr) 未在 {TTS_SERVER_READY_TIMEOUT_S:.0f}s 内就绪。")

    def connect_wakeword(self) -> MinimalWebSocket | None:
        if not self.wake_available or self.wake_port is None:
            return None
        ws = MinimalWebSocket(STT_HOST, self.wake_port, "/v1/wake", self.wake_token)
        ws.connect()
        ws.send_text(json.dumps({"schemaVersion": 1, "type": "hello", "token": self.wake_token}))
        hello = ws.recv_message(10.0)
        parsed = json.loads(hello.decode("utf-8"))
        if parsed.get("type") != "hello_ack":
            raise AssistantError("openWakeWord 未确认 hello。")
        self.ws = ws
        return ws

    # ---- Wake state machine ----

    def _send_mode(self, ws: MinimalWebSocket, mode: str) -> None:
        ws.send_text(json.dumps({"schemaVersion": 1, "type": "mode", "mode": mode}))
        deadline = time.monotonic() + WORKER_MODE_TIMEOUT_MS / 1000
        while time.monotonic() < deadline:
            try:
                message = json.loads(ws.recv_message(3.0).decode("utf-8"))
            except (TimeoutError, socket.timeout, json.JSONDecodeError, UnicodeDecodeError, AssistantError):
                raise AssistantError("openWakeWord 未确认模式切换。")
            if message.get("type") == "mode_ack":
                return
        raise AssistantError("openWakeWord 未确认模式切换。")

    def _tts(self, text: str) -> bytes:
        assert self.tts_endpoint is not None
        data = json.dumps({"input": text}).encode("utf-8")
        request = urllib.request.Request(self.tts_endpoint, data=data, method="POST")
        request.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(request, timeout=600.0) as response:
                wav = response.read()
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", "replace")[:500]
            raise AssistantError(f"TTS HTTP {error.code}: {detail}") from error
        except urllib.error.URLError as error:
            raise AssistantError(f"无法连接 TTS: {error.reason}") from error
        if not wav or not wav.startswith(b"RIFF"):
            raise AssistantError("TTS 返回的不是合法 WAV 数据。")
        return wav

    def _stt(self, pcm: bytes) -> str:
        wav = make_wav(pcm, WAKE_SAMPLE_RATE)
        result = http_post_audio(
            self.stt_endpoint,
            {},
            wav,
            "voice.wav",
            {"model": STT_API_MODEL, "response_format": "json", "language": STT_LANGUAGE},
        )
        text = result.get("text")
        if not isinstance(text, str):
            raise AssistantError("STT 未返回 text 字段。")
        return text.strip()

    def _deepseek(self, user_text: str) -> str:
        if not self.deepseek_key:
            raise AssistantError("缺少 DEEPSEEK_API_KEY（请在 .env 中配置）。")
        messages = [{"role": "system", "content": self.system_prompt}]
        messages.extend(self.history[-10:])
        messages.append({"role": "user", "content": user_text})
        url = f"{self.deepseek_base}/chat/completions"
        result = http_post_json(
            url,
            {"Authorization": f"Bearer {self.deepseek_key}"},
            {"model": self.deepseek_model, "messages": messages, "stream": False,
             "temperature": 0.6},
        )
        choices = result.get("choices")
        if not isinstance(choices, list) or not choices:
            raise AssistantError("DeepSeek 未返回 choices。")
        content = choices[0].get("message", {}).get("content")
        if not isinstance(content, str):
            raise AssistantError("DeepSeek 回复缺少 content。")
        content = content.strip()
        self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": content})
        return content

    def _play_tts(self, text: str) -> None:
        """Synthesize and play the reply.

        Long replies (multiple sentences): sentence splitting + streaming synthesis. A producer
        thread requests the TTS streaming endpoint sentence by sentence (stream:true returns chunked
        raw PCM), feeding the chunks through a queue to ffplay for real-time continuous playback;
        synthesis and playback pipelines overlap, so the first sentence starts within about 1s
        instead of waiting for the whole reply to be synthesized.
        Fallback: when ffplay is missing or the server does not support streaming, pre-synthesize
        sentence by sentence (background thread) → afplay continuous playback. Short text (single
        sentence) keeps the original whole-sentence synthesis + afplay.
        """
        started = time.monotonic()
        sentences = split_sentences(text)
        if not sentences:
            return
        if len(sentences) == 1:
            wav = self._tts(text)
            play_wav(wav)
            elapsed = time.monotonic() - started
            if self.tts_sample_rate is not None:
                duration = max(0.0, (len(wav) - 44) / 2 / self.tts_sample_rate)
                rtf = elapsed / duration if duration > 0 else 0.0
                print(
                    f"[voice-assistant] TTS 合成 {elapsed:.2f}s"
                    f"（音频 {duration:.1f}s, RTF {rtf:.2f}）"
                )
            else:
                print(f"[voice-assistant] TTS 合成 {elapsed:.2f}s")
            return

        print(f"[voice-assistant] 回复 {len(sentences)} 句，开始分句流式合成…")
        pcm_played = 0
        streamed = False
        if self.tts_endpoint is not None and shutil.which("ffplay"):
            try:
                pcm_played = self._tts_stream_play(sentences)
                streamed = True
            except AssistantError as error:
                print(f"[voice-assistant] 流式播放不可用，回退逐句合成: {error}")
        if not streamed:
            pcm_played = self._tts_sentences_play(sentences)
        elapsed = time.monotonic() - started
        if self.tts_sample_rate is not None and pcm_played > 0:
            print(
                f"[voice-assistant] 播报完成（音频约 {pcm_played / 2 / self.tts_sample_rate:.1f}s，"
                f"耗时 {elapsed:.2f}s）"
            )
        else:
            print(f"[voice-assistant] 播报完成，耗时 {elapsed:.2f}s")

    def _tts_stream_play(self, sentences: list[str]) -> int:
        """Streaming per-sentence synthesis: PCM chunks are fed to ffplay via a queue for real-time playback. Returns the number of PCM bytes played.

        Raises AssistantError when the server does not support streaming (response is not audio/pcm),
        letting the caller fall back; on mid-synthesis failure it prints and keeps the part already played.
        """
        assert self.tts_endpoint is not None
        unsupported = object()
        chunks: queue.Queue[object] = queue.Queue()
        total_pcm = 0
        lock = threading.Lock()

        def producer() -> None:
            nonlocal total_pcm
            try:
                for sentence in sentences:
                    if not sentence.strip():
                        continue
                    data = json.dumps({"input": sentence, "stream": True}).encode("utf-8")
                    request = urllib.request.Request(self.tts_endpoint, data=data, method="POST")
                    request.add_header("Content-Type", "application/json")
                    with urllib.request.urlopen(request, timeout=600.0) as response:
                        if "audio/pcm" not in (response.headers.get("Content-Type") or ""):
                            chunks.put(unsupported)
                            return
                        while True:
                            chunk = response.read(65536)
                            if not chunk:
                                break
                            chunks.put(chunk)
                            with lock:
                                total_pcm += len(chunk)
            except (urllib.error.HTTPError, urllib.error.URLError, OSError) as error:
                print(f"[voice-assistant] TTS 流式合成中断: {error}")
            finally:
                chunks.put(None)

        player = subprocess.Popen(
            ["ffplay", "-v", "quiet", "-nodisp", "-autoexit", "-fflags", "nobuffer",
             "-f", "s16le", "-ar", str(TTS_SAMPLE_RATE), "-"],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        thread = threading.Thread(target=producer, daemon=True)
        thread.start()
        assert player.stdin is not None
        try:
            while True:
                item = chunks.get()
                if item is unsupported:
                    raise AssistantError("TTS 服务器未启用流式输出（响应非 audio/pcm）。")
                if item is None:
                    break
                try:
                    player.stdin.write(item)
                except (BrokenPipeError, OSError):
                    break  # player exited early (e.g. user interrupt), discard the remaining audio
        finally:
            try:
                player.stdin.close()
            except OSError:
                pass
            thread.join(timeout=10.0)
            try:
                player.wait(timeout=600.0)
            except subprocess.TimeoutExpired:
                player.kill()
        with lock:
            return total_pcm

    def _tts_sentences_play(self, sentences: list[str]) -> int:
        """Fallback: a background thread synthesizes each sentence into a whole WAV → queue → afplay continuous playback."""
        wavs: queue.Queue[bytes | None] = queue.Queue()
        total_pcm = 0
        lock = threading.Lock()

        def producer() -> None:
            nonlocal total_pcm
            try:
                for sentence in sentences:
                    if not sentence.strip():
                        continue
                    wav = self._tts(sentence)
                    wavs.put(wav)
                    with lock:
                        total_pcm += max(0, len(wav) - 44)
            except AssistantError as error:
                print(f"[voice-assistant] TTS 分句合成失败: {error}")
            finally:
                wavs.put(None)

        thread = threading.Thread(target=producer, daemon=True)
        thread.start()
        while True:
            wav = wavs.get()
            if wav is None:
                break
            play_wav(wav)
        thread.join(timeout=10.0)
        with lock:
            return total_pcm

    # ---- Main loop ----

    def run(self) -> None:
        print(f"[voice-assistant] STT: {self.stt_endpoint}")
        if self.tts_endpoint is not None:
            print(f"[voice-assistant] TTS: {self.tts_endpoint} (voice={self.tts_voice})")
        if self.wake_available:
            print(f"[voice-assistant] 唤醒: ws://{STT_HOST}:{self.wake_port}/v1/wake "
                  f"(说唤醒词开始对话)")
        else:
            print("[voice-assistant] 唤醒未启用，进入持续聆听模式（说任意话开始对话）。")

        self.mic = MicrophoneReader(self.mic_device)
        self.mic.start()

        ws = self.connect_wakeword()
        if ws is not None:
            self._send_mode(ws, "armed")

        state = "armed" if ws is not None else "listening"
        segment_pcm = bytearray()
        voice_active = False
        last_voice_at = time.monotonic()
        segment_started_at: float | None = None
        energy_active_frames = 0
        energy_inactive_frames = 0

        print("[voice-assistant] 就绪。Ctrl+C 退出。")
        try:
            while True:
                frame = self.mic.read_frame() if self.mic else None
                if frame is None:
                    time.sleep(0.05)
                    continue

                if ws is not None and state == "armed":
                    try:
                        ws.send_binary(frame)
                    except BrokenPipeError:
                        child_alive = bool(self.wake_proc and self.wake_proc.process
                                          and self.wake_proc.process.poll() is None)
                        print(f"[debug] BROKENPIPE: sidecar child alive={child_alive} port={self.wake_port}")
                        raise
                    message = self._recv_event(ws)
                    if isinstance(message, dict) and message.get("type") == "wake":
                        ack = pick_acknowledgement(self.acknowledgements)
                        print(f"[voice-assistant] 唤醒命中，播放应答 “{ack}” …")
                        self._send_mode(ws, "paused")
                        try:
                            self._play_tts(ack)
                        except AssistantError as error:
                            print(f"[voice-assistant] 应答播放失败: {error}")
                        time.sleep(ASSISTANT_COOLDOWN_MS / 1000)
                        if self.mic is not None:
                            self.mic.drain()  # discard the self-voice picked up by the microphone while the acknowledgement played
                        self._send_mode(ws, "listening")
                        state = "listening"
                        segment_pcm = bytearray()
                        voice_active = False
                        segment_started_at = None
                        last_voice_at = time.monotonic()
                        print("[voice-assistant] 聆听中…")
                    continue

                if state == "listening":
                    segment_pcm.extend(frame)
                    if ws is not None:
                        ws.send_binary(frame)
                        message = self._recv_event(ws)
                        if isinstance(message, dict) and message.get("type") == "voice":
                            active = bool(message.get("active"))
                            last_voice_at = time.monotonic()
                            if active:
                                if not voice_active:
                                    segment_started_at = time.monotonic()
                                voice_active = True
                            elif voice_active:
                                # the sidecar already debounces consecutive frames; a single active=False means the speech segment ended
                                voice_active = False
                                segment_started_at = None
                                submitted = self._finish_segment(ws, bytes(segment_pcm))
                                segment_pcm = bytearray()
                                state = self._after_submit(ws, submitted)
                    else:
                        # No wake-word gate: use the simple energy VAD to segment speech
                        active, _ = frame_energy(frame)
                        if active:
                            energy_active_frames += 1
                            energy_inactive_frames = 0
                            if energy_active_frames >= ENERGY_VAD_ACTIVE_FRAMES:
                                if not voice_active:
                                    segment_started_at = time.monotonic()
                                voice_active = True
                                last_voice_at = time.monotonic()
                        else:
                            energy_active_frames = 0
                            if voice_active:
                                energy_inactive_frames += 1
                                last_voice_at = time.monotonic()
                                if energy_inactive_frames >= ENERGY_VAD_INACTIVE_FRAMES:
                                    voice_active = False
                                    segment_started_at = None
                                    submitted = self._finish_segment(None, bytes(segment_pcm))
                                    segment_pcm = bytearray()
                                    energy_active_frames = 0
                                    energy_inactive_frames = 0
                                    state = self._after_submit(None, submitted)
                    # Speech segment ran too long (e.g. ambient noise keeps VAD active): force-end it;
                    # _submit_segment's checks (too short / empty STT text) filter invalid input so it never reaches the LLM
                    if (voice_active and segment_started_at is not None
                            and time.monotonic() - segment_started_at > MAX_SEGMENT_SECONDS):
                        print(f"[voice-assistant] 语音段超过 {MAX_SEGMENT_SECONDS:.0f}s，强制结束。")
                        voice_active = False
                        segment_started_at = None
                        submitted = self._finish_segment(ws, bytes(segment_pcm))
                        segment_pcm = bytearray()
                        energy_active_frames = 0
                        energy_inactive_frames = 0
                        state = self._after_submit(ws, submitted)
                    # Listening timeout: no valid speech, discard leftovers and return to armed (terminal prints the state change)
                    if time.monotonic() - last_voice_at > CONVERSATION_SILENCE_MS / 1000:
                        segment_pcm = bytearray()
                        voice_active = False
                        segment_started_at = None
                        energy_active_frames = 0
                        energy_inactive_frames = 0
                        last_voice_at = time.monotonic()
                        if ws is not None:
                            self._send_mode(ws, "armed")
                            state = "armed"
                            print(f"[voice-assistant] 聆听超时（{CONVERSATION_SILENCE_MS / 1000:.0f} 秒无有效语音），回到待唤醒状态。")
                        else:
                            state = "listening"
                            print(f"[voice-assistant] 聆听超时（{CONVERSATION_SILENCE_MS / 1000:.0f} 秒无有效语音），继续聆听…")
                    continue

        except KeyboardInterrupt:
            print("\n[voice-assistant] 退出。")
        finally:
            self._cleanup()

    def _recv_event(self, ws: MinimalWebSocket) -> dict[str, object] | None:
        """Non-blockingly read one wake event; returns None when there is no message or the connection errors."""
        try:
            raw = ws.recv_message(0.05)
        except (TimeoutError, socket.timeout):
            return None
        except Exception:
            return None
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
        return parsed if isinstance(parsed, dict) else None

    def _finish_segment(self, ws: MinimalWebSocket | None, pcm: bytes) -> bool:
        """End of speech segment: pause wake detection → submit STT/DeepSeek/TTS → cooldown. Returns whether the submission succeeded."""
        if ws is not None:
            self._send_mode(ws, "paused")
        submitted = self._submit_segment(pcm)
        time.sleep(ASSISTANT_COOLDOWN_MS / 1000)
        # Discard microphone buffers that accumulated during reply playback / the whole round,
        # so self-voice or ambient leftovers are not re-captured after returning to armed/listening
        # (false wake-ups or spurious LLM input)
        if self.mic is not None:
            self.mic.drain()
        return submitted

    def _after_submit(self, ws: MinimalWebSocket | None, submitted: bool) -> str:
        """Restore state and print terminal status after a submission. Returns the next state."""
        if ws is not None:
            self._send_mode(ws, "armed")
            if submitted:
                new_state = "armed"
                print("[voice-assistant] 回到待唤醒状态。")
            else:
                new_state = "armed"
                print("[voice-assistant] 未获得有效语音，回到待唤醒状态。")
        else:
            new_state = "listening"
            if submitted:
                print("[voice-assistant] 回到聆听状态。")
            else:
                print("[voice-assistant] 未获得有效语音，继续聆听…")
        return new_state

    def _submit_segment(self, pcm: bytes) -> bool:
        samples = len(pcm) // 2
        if samples < MIN_SEGMENT_SAMPLES:
            print("[voice-assistant] 语音段过短，忽略。")
            return False
        print(f"[voice-assistant] 语音段 {samples / WAKE_SAMPLE_RATE:.1f}s → 识别中…")
        try:
            text = self._stt(pcm)
        except AssistantError as error:
            print(f"[voice-assistant] STT 失败: {error}")
            return False
        if not text:
            print("[voice-assistant] 未识别到文本。")
            return False
        print(f"[voice-assistant] 你说: {text}")
        try:
            reply = self._deepseek(text)
        except AssistantError as error:
            print(f"[voice-assistant] DeepSeek 失败: {error}")
            return False
        print(f"[voice-assistant] AI Chat: {reply}")
        try:
            self._play_tts(reply)
        except AssistantError as error:
            print(f"[voice-assistant] TTS 播放失败: {error}")
        return True

    def _cleanup(self) -> None:
        if self.ws is not None:
            try:
                self.ws.close()
            except Exception:
                pass
            self.ws = None
        if self.mic is not None:
            self.mic.stop()
            self.mic = None
        for proc in (self.wake_proc, self.tts_proc, self.stt_proc):
            if proc is not None:
                proc.stop()
                proc.process = None


def main() -> None:
    env_path = APP_ROOT / ".env"
    env = load_env(env_path)
    if not env.get("DEEPSEEK_API_KEY"):
        print("错误：缺少 DEEPSEEK_API_KEY。请在项目根目录创建 .env 并写入 DEEPSEEK_API_KEY=sk-...",
              file=sys.stderr)
        sys.exit(2)

    assistant = VoiceAssistant(env)
    try:
        assistant.start_services()
    except AssistantError as error:
        print(f"启动失败: {error}", file=sys.stderr)
        assistant._cleanup()
        sys.exit(1)

    def handle_sigint(_signum: int, _frame: object) -> None:
        raise KeyboardInterrupt()

    signal.signal(signal.SIGINT, handle_sigint)
    assistant.run()


# ---------------------------------------------------------------------------
# Wake-word sidecar (--sidecar subcommand; run by this script as a subprocess in
# its dedicated runtime environment)
# openwakeword / websockets / numpy are loaded only in --sidecar mode
# ---------------------------------------------------------------------------

SCHEMA_VERSION = 1
LOOPBACK_HOST = "127.0.0.1"
WEBSOCKET_PATH = "/v1/wake"
SAMPLE_RATE = 16_000
FRAME_SAMPLES = 1_280
FRAME_BYTES = FRAME_SAMPLES * 2
CONTROL_MESSAGE_MAX_BYTES = 1_024
HELLO_TIMEOUT_SECONDS = 5.0

WAKE_THRESHOLD = 0.5
WAKE_CONSECUTIVE_FRAMES = 2
WAKE_DEBOUNCE_SECONDS = 2.0
VAD_THRESHOLD = 0.5
VAD_RELEASE_THRESHOLD = 0.35
VAD_START_CONSECUTIVE_FRAMES = 2
VAD_STOP_CONSECUTIVE_FRAMES = 4

ALLOWED_ORIGINS = frozenset(
    {
        "file://",
        "null",
        "http://localhost:5174",
    }
)
ALLOWED_MODES = frozenset({"armed", "listening", "paused", "reset"})
TOKEN_PATTERN = re.compile(r"^[A-Za-z0-9_-]{43,342}$")


class ConfigurationError(ValueError):
    """Raised when a startup argument violates the sidecar trust boundary."""


class ProtocolError(ValueError):
    """Raised when a client message violates the WebSocket protocol."""

    def __init__(self, message: str, close_code: int = 1008) -> None:
        super().__init__(message)
        self.close_code = close_code


@dataclass(frozen=True)
class ServerConfiguration:
    host: str
    port: int
    token: str
    wake_model: Path
    melspec_model: Path
    embedding_model: Path
    vad_model: Path
    custom_verifier: Optional[Path] = None
    custom_verifier_threshold: float = 0.3

    @property
    def inference_framework(self) -> str:
        return "onnx" if self.wake_model.suffix.lower() == ".onnx" else "tflite"

    @property
    def prediction_key(self) -> str:
        return self.wake_model.stem


def require_model_file(raw_path: str, label: str) -> Path:
    """Model files are placed manually by the user in the dedicated directory; only existence/regular-file checks are done, with no version or digest verification."""
    path = Path(raw_path)
    if not path.is_absolute():
        raise ConfigurationError(f"{label} path must be absolute")
    try:
        info = path.lstat()
    except OSError as exc:
        raise ConfigurationError(f"{label} file is unavailable: {path}") from exc
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        raise ConfigurationError(f"{label} must be a regular non-symlink file: {path}")
    if info.st_size <= 0:
        raise ConfigurationError(f"{label} must not be empty: {path}")
    return path


def validate_token(token: str) -> str:
    if not TOKEN_PATTERN.fullmatch(token):
        raise ConfigurationError(
            "token must be canonical URL-safe base64 encoding at least 32 random bytes"
        )
    padding = "=" * ((4 - len(token) % 4) % 4)
    try:
        decoded = base64.b64decode(token + padding, altchars=b"-_", validate=True)
    except (ValueError, TypeError) as exc:
        raise ConfigurationError("token is not valid URL-safe base64") from exc
    if len(decoded) < 32 or len(set(decoded)) < 16:
        raise ConfigurationError("token does not meet the minimum entropy policy")
    canonical = base64.urlsafe_b64encode(decoded).decode("ascii").rstrip("=")
    if not hmac.compare_digest(canonical, token):
        raise ConfigurationError("token must use canonical URL-safe base64")
    return token


def _parse_port(value: str) -> int:
    try:
        port = int(value, 10)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("port must be an integer") from exc
    if port < 0 or port > 65_535:
        raise argparse.ArgumentTypeError("port must be between 0 and 65535")
    return port


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the authenticated openWakeWord loopback sidecar.",
        allow_abbrev=False,
    )
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", required=True, type=_parse_port)
    parser.add_argument("--token", required=True)
    parser.add_argument("--wake-model", required=True, help="唤醒词模型（.onnx 或 .tflite）。")
    parser.add_argument("--melspec-model", required=True, help="melspectrogram 特征模型。")
    parser.add_argument("--embedding-model", required=True, help="embedding 特征模型。")
    parser.add_argument("--vad-model", required=True, help="Silero VAD 模型。")
    parser.add_argument(
        "--custom-verifier",
        help="可选：自定义 verifier 模型（train_wakeword_verifier 输出的 .pkl）。",
    )
    parser.add_argument(
        "--custom-verifier-threshold",
        type=float,
        default=0.3,
        help="verifier 调用阈值（默认 0.3，须在 (0, 1) 之间）。",
    )
    return parser


def parse_configuration(argv: Optional[Sequence[str]] = None) -> ServerConfiguration:
    args = build_argument_parser().parse_args(argv)
    if args.host != LOOPBACK_HOST:
        raise ConfigurationError(f"host must be exactly {LOOPBACK_HOST}")
    token = validate_token(args.token)
    configuration = ServerConfiguration(
        host=args.host,
        port=args.port,
        token=token,
        wake_model=require_model_file(args.wake_model, "wake-word model"),
        melspec_model=require_model_file(args.melspec_model, "melspectrogram model"),
        embedding_model=require_model_file(args.embedding_model, "embedding model"),
        vad_model=require_model_file(args.vad_model, "VAD model"),
        custom_verifier=verify_verifier_file(args.custom_verifier) if args.custom_verifier else None,
        custom_verifier_threshold=args.custom_verifier_threshold,
    )
    if configuration.custom_verifier is not None and not (
        0.0 < configuration.custom_verifier_threshold < 1.0
    ):
        raise ConfigurationError("custom verifier threshold must be in (0, 1)")
    return configuration


def verify_verifier_file(raw_path: str) -> Path:
    """Validate the custom verifier model (user-trained artifact; only existence/size checks)."""
    path = require_model_file(raw_path, "custom verifier")
    if path.stat().st_size > 64 * 1024 * 1024:
        raise ConfigurationError("custom verifier size must not exceed 64 MiB")
    return path


def _finite_score(value: Any, label: str) -> float:
    try:
        score = float(value)
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"{label} returned a non-numeric score") from exc
    if not math.isfinite(score) or score < 0.0 or score > 1.0:
        raise RuntimeError(f"{label} returned a score outside [0, 1]")
    return score


class OpenWakeWordEngine:
    """Thin, injectable wrapper around one pinned openWakeWord profile."""

    def __init__(self, model: Any, numpy_module: Any, prediction_key: str) -> None:
        self._model = model
        self._numpy = numpy_module
        self._model_name = prediction_key
        self._vad = model.vad

    @classmethod
    def create(
        cls,
        configuration: ServerConfiguration,
        *,
        openwakeword_module: Any = None,
        numpy_module: Any = None,
    ) -> "OpenWakeWordEngine":
        if openwakeword_module is None or numpy_module is None:
            with contextlib.redirect_stdout(sys.stderr):
                if openwakeword_module is None:
                    import openwakeword as imported_openwakeword

                    openwakeword_module = imported_openwakeword
                if numpy_module is None:
                    import numpy as imported_numpy

                    numpy_module = imported_numpy

        original_vad = openwakeword_module.VAD
        explicit_vad_path = str(configuration.vad_model)
        constructed_vads: list[Any] = []

        def configured_vad(*args: Any, **kwargs: Any) -> Any:
            if args or "model_path" in kwargs:
                raise RuntimeError(
                    "openWakeWord attempted to override the pinned VAD path"
                )
            vad = original_vad(model_path=explicit_vad_path, **kwargs)
            constructed_vads.append(vad)
            return vad

        openwakeword_module.VAD = configured_vad
        try:
            with contextlib.redirect_stdout(sys.stderr):
                model_kwargs: dict[str, object] = {
                    "wakeword_models": [str(configuration.wake_model)],
                    "inference_framework": configuration.inference_framework,
                    "vad_threshold": VAD_THRESHOLD,
                    "melspec_model_path": str(configuration.melspec_model),
                    "embedding_model_path": str(configuration.embedding_model),
                }
                if configuration.custom_verifier is not None:
                    model_kwargs["custom_verifier_models"] = {
                        configuration.prediction_key: str(configuration.custom_verifier)
                    }
                    model_kwargs["custom_verifier_threshold"] = (
                        configuration.custom_verifier_threshold
                    )
                model = openwakeword_module.Model(**model_kwargs)
        finally:
            openwakeword_module.VAD = original_vad

        model_names = set(getattr(model, "models", {}).keys())
        if model_names != {configuration.prediction_key}:
            raise RuntimeError(
                "openWakeWord did not load exactly the "
                f"{configuration.prediction_key} model"
            )
        model_outputs = getattr(model, "model_outputs", None)
        if (
            not isinstance(model_outputs, Mapping)
            or set(model_outputs) != {configuration.prediction_key}
            or model_outputs[configuration.prediction_key] != 1
        ):
            raise RuntimeError(
                f"{configuration.prediction_key} must be a single-output "
                "wake-word model"
            )
        if len(constructed_vads) != 1 or model.vad is not constructed_vads[0]:
            raise RuntimeError("openWakeWord did not initialize the pinned Silero VAD")
        return cls(model, numpy_module, configuration.prediction_key)

    def _samples(self, frame: bytes) -> Any:
        if len(frame) != FRAME_BYTES:
            raise RuntimeError("internal audio frame length invariant failed")
        samples = self._numpy.frombuffer(frame, dtype=self._numpy.int16)
        if int(getattr(samples, "size", -1)) != FRAME_SAMPLES:
            raise RuntimeError("PCM frame did not decode to 1280 samples")
        return samples

    def wake_score(self, frame: bytes) -> float:
        predictions = self._model.predict(self._samples(frame))
        if not isinstance(predictions, Mapping) or self._model_name not in predictions:
            raise RuntimeError(
                f"openWakeWord omitted the {self._model_name} prediction"
            )
        return _finite_score(predictions[self._model_name], "openWakeWord")

    def vad_score(self, frame: bytes) -> float:
        score = self._vad.predict(self._samples(frame), frame_size=640)
        return _finite_score(score, "Silero VAD")

    def reset(self) -> None:
        self._model.reset()
        reset_states = getattr(self._vad, "reset_states", None)
        if not callable(reset_states):
            raise RuntimeError("Silero VAD does not expose reset_states")
        reset_states()
        prediction_buffer = getattr(self._vad, "prediction_buffer", None)
        if prediction_buffer is not None:
            prediction_buffer.clear()


def _event(event_type: str, **values: Any) -> dict[str, Any]:
    return {"schemaVersion": SCHEMA_VERSION, "type": event_type, **values}


class WakeSession:
    """Per-client wake/VAD state machine; it never retains raw PCM frames."""

    def __init__(
        self,
        engine: Any,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._engine = engine
        self._clock = clock
        self.mode = "paused"
        self._last_wake_at = float("-inf")
        self._wake_consecutive = 0
        self._voice_active = False
        self._voice_start_consecutive = 0
        self._voice_stop_consecutive = 0

    def _clear_detection_state(self) -> None:
        self._wake_consecutive = 0
        self._voice_active = False
        self._voice_start_consecutive = 0
        self._voice_stop_consecutive = 0

    def set_mode(self, requested_mode: str) -> dict[str, Any]:
        if requested_mode not in ALLOWED_MODES:
            raise ProtocolError("unsupported mode")
        if requested_mode == "reset":
            self._engine.reset()
            self._clear_detection_state()
            self._last_wake_at = float("-inf")
            self.mode = "paused"
            return _event("mode_ack", mode="reset")

        if requested_mode != self.mode:
            self._engine.reset()
            self._clear_detection_state()
            self.mode = requested_mode
        return _event("mode_ack", mode=self.mode)

    def process_frame(self, frame: bytes) -> list[dict[str, Any]]:
        if len(frame) != FRAME_BYTES:
            raise ProtocolError("binary messages must be exactly 2560 bytes", 1009)
        if self.mode == "paused":
            return []
        if self.mode == "armed":
            return self._process_armed(frame)
        if self.mode == "listening":
            return self._process_listening(frame)
        raise RuntimeError("invalid internal mode")

    def _process_armed(self, frame: bytes) -> list[dict[str, Any]]:
        score = self._engine.wake_score(frame)
        now = self._clock()
        if now - self._last_wake_at < WAKE_DEBOUNCE_SECONDS:
            self._wake_consecutive = 0
            return []
        if score < WAKE_THRESHOLD:
            self._wake_consecutive = 0
            return []

        self._wake_consecutive += 1
        if self._wake_consecutive < WAKE_CONSECUTIVE_FRAMES:
            return []
        self._wake_consecutive = 0
        self._last_wake_at = now
        return [_event("wake", score=round(score, 6))]

    def _process_listening(self, frame: bytes) -> list[dict[str, Any]]:
        score = self._engine.vad_score(frame)
        if self._voice_active:
            self._voice_start_consecutive = 0
            if score >= VAD_RELEASE_THRESHOLD:
                self._voice_stop_consecutive = 0
                return [_event("voice", active=True, score=round(score, 6))]
            self._voice_stop_consecutive += 1
            if self._voice_stop_consecutive >= VAD_STOP_CONSECUTIVE_FRAMES:
                self._voice_active = False
                self._voice_stop_consecutive = 0
                return [_event("voice", active=False, score=round(score, 6))]
            return []

        self._voice_stop_consecutive = 0
        if score >= VAD_THRESHOLD:
            self._voice_start_consecutive += 1
        else:
            self._voice_start_consecutive = 0
        if self._voice_start_consecutive >= VAD_START_CONSECUTIVE_FRAMES:
            self._voice_active = True
            self._voice_start_consecutive = 0
            return [_event("voice", active=True, score=round(score, 6))]
        return []


def _encoded_json_size(message: str) -> int:
    return len(message.encode("utf-8", errors="strict"))


def _parse_json_object(message: Any) -> dict[str, Any]:
    if not isinstance(message, str):
        raise ProtocolError("control messages must be UTF-8 JSON text", 1003)
    try:
        encoded_size = _encoded_json_size(message)
    except UnicodeError as exc:
        raise ProtocolError("malformed UTF-8 control message") from exc
    if encoded_size > CONTROL_MESSAGE_MAX_BYTES:
        raise ProtocolError("control message is too large", 1009)
    try:
        value = json.loads(message)
    except (json.JSONDecodeError, UnicodeError) as exc:
        raise ProtocolError("malformed JSON control message") from exc
    if type(value) is not dict:
        raise ProtocolError("control message must be a JSON object")
    return value


def parse_hello(message: Any, expected_token: str) -> None:
    value = _parse_json_object(message)
    if set(value) != {"schemaVersion", "type", "token"}:
        raise ProtocolError("invalid hello fields")
    if (
        type(value["schemaVersion"]) is not int
        or value["schemaVersion"] != SCHEMA_VERSION
    ):
        raise ProtocolError("unsupported schema version")
    if value["type"] != "hello" or not isinstance(value["token"], str):
        raise ProtocolError("invalid hello message")
    if not hmac.compare_digest(value["token"], expected_token):
        raise ProtocolError("authentication failed")


def parse_mode(message: Any) -> str:
    value = _parse_json_object(message)
    if set(value) != {"schemaVersion", "type", "mode"}:
        raise ProtocolError("invalid mode fields")
    if (
        type(value["schemaVersion"]) is not int
        or value["schemaVersion"] != SCHEMA_VERSION
    ):
        raise ProtocolError("unsupported schema version")
    if value["type"] != "mode" or not isinstance(value["mode"], str):
        raise ProtocolError("invalid mode message")
    if value["mode"] not in ALLOWED_MODES:
        raise ProtocolError("unsupported mode")
    return value["mode"]


def serialize_event(value: Mapping[str, Any]) -> str:
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def _request_path(websocket: Any, legacy_path: Optional[str]) -> Optional[str]:
    if legacy_path is not None:
        return legacy_path
    request = getattr(websocket, "request", None)
    path = getattr(request, "path", None)
    if isinstance(path, str):
        return path
    path = getattr(websocket, "path", None)
    return path if isinstance(path, str) else None


def _request_origin(websocket: Any) -> Optional[str]:
    request = getattr(websocket, "request", None)
    headers = getattr(request, "headers", None)
    if headers is None:
        headers = getattr(websocket, "request_headers", None)
    if headers is None:
        return None
    try:
        origin = headers.get("Origin")
    except Exception as exc:
        raise ProtocolError("invalid Origin header") from exc
    return origin if isinstance(origin, str) else None


async def _close_policy(websocket: Any, error: ProtocolError) -> None:
    with contextlib.suppress(Exception):
        await websocket.close(code=error.close_code, reason=str(error)[:120])


async def handle_connection(
    websocket: Any,
    configuration: ServerConfiguration,
    engine_factory: Callable[[], Any],
    *,
    legacy_path: Optional[str] = None,
    clock: Callable[[], float] = time.monotonic,
    session_lock: Optional[asyncio.Lock] = None,
) -> None:
    try:
        if _request_path(websocket, legacy_path) != WEBSOCKET_PATH:
            raise ProtocolError("unsupported WebSocket path")
        if _request_origin(websocket) not in ALLOWED_ORIGINS:
            raise ProtocolError("Origin is not allowed")
        try:
            hello = await asyncio.wait_for(
                websocket.recv(), timeout=HELLO_TIMEOUT_SECONDS
            )
        except asyncio.TimeoutError as exc:
            raise ProtocolError("hello timeout") from exc
        parse_hello(hello, configuration.token)
    except ProtocolError as error:
        await _close_policy(websocket, error)
        return
    except Exception:
        return

    lock_acquired = False
    try:
        if session_lock is not None:
            if session_lock.locked():
                raise ProtocolError("another client is already active")
            await session_lock.acquire()
            lock_acquired = True
        session = WakeSession(engine_factory(), clock=clock)
        await websocket.send(
            serialize_event(
                _event(
                    "hello_ack",
                    mode=session.mode,
                    sampleRate=SAMPLE_RATE,
                    frameSamples=FRAME_SAMPLES,
                )
            )
        )
        async for message in websocket:
            try:
                if isinstance(message, bytes):
                    events = session.process_frame(message)
                else:
                    mode = parse_mode(message)
                    events = [session.set_mode(mode)]
                for event in events:
                    await websocket.send(serialize_event(event))
            except ProtocolError as error:
                await _close_policy(websocket, error)
            except Exception as exc:
                if os.environ.get("AI_CHAT_SIDECAR_DEBUG"):
                    import traceback as _tb
                    with open(str(APP_ROOT / ".cache" / "wakeword-runtime" / "sidecar.err"), "a",
                              encoding="utf-8") as _handle:
                        _tb.print_exc(file=_handle)
                raise
                return
            except Exception:
                await _close_policy(
                    websocket, ProtocolError("audio inference failed", 1011)
                )
                return
    except ProtocolError as error:
        await _close_policy(websocket, error)
    except asyncio.CancelledError:
        raise
    except Exception:
        with contextlib.suppress(Exception):
            await websocket.close(code=1011, reason="session initialization failed")
    finally:
        if lock_acquired and session_lock is not None:
            session_lock.release()


def _load_websocket_serve() -> Any:
    try:
        from websockets.asyncio.server import serve
    except ImportError:
        try:
            from websockets.server import serve
        except ImportError as exc:
            raise RuntimeError(
                "the Python 'websockets' package is required to run the wake-word sidecar"
            ) from exc
    return serve


async def run_server(
    configuration: ServerConfiguration,
    *,
    engine: Optional[Any] = None,
    serve_factory: Any = None,
) -> None:
    if engine is None:
        engine = OpenWakeWordEngine.create(configuration)

    serve = serve_factory if serve_factory is not None else _load_websocket_serve()
    session_lock = asyncio.Lock()

    async def connection_handler(websocket: Any, *args: Any) -> None:
        legacy_path = args[0] if args and isinstance(args[0], str) else None
        await handle_connection(
            websocket,
            configuration,
            lambda: engine,
            legacy_path=legacy_path,
            session_lock=session_lock,
        )

    async with serve(
        connection_handler,
        configuration.host,
        configuration.port,
        origins=tuple(sorted(ALLOWED_ORIGINS)),
        max_size=FRAME_BYTES,
        max_queue=4,
        compression=None,
        # The client main loop is single-threaded: while _submit_segment (STT→DeepSeek→TTS→afplay
        # playback) runs, it does not read the socket, so it cannot answer keepalive pings. This is
        # a loopback single-client app, so disabling ping keepalive cannot leak the session lock
        # (when the client dies, the server's blocking read gets EOF and exits).
        ping_interval=None,
        ping_timeout=None,
        close_timeout=5,
    ) as server:
        sockets = getattr(server, "sockets", None)
        if not sockets:
            raise RuntimeError("WebSocket server did not expose a listening socket")
        bound_port = int(sockets[0].getsockname()[1])
        ready = {
            "schemaVersion": SCHEMA_VERSION,
            "type": "ready",
            "host": LOOPBACK_HOST,
            "port": bound_port,
        }
        print(serialize_event(ready), flush=True)
        await server.serve_forever()


def sidecar_main(argv: Optional[Sequence[str]] = None) -> int:
    # Redirect stderr (including the C-level fd 2) to devnull: the parent merges stderr into the
    # same pipe, and noise such as onnxruntime telemetry would corrupt the ready JSON line; the
    # ready state is conveyed via a single stdout line.
    try:
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull_fd, 2)
        os.close(devnull_fd)
    except OSError:
        pass
    sys.stderr = open(os.devnull, "w", encoding="utf-8")
    try:
        configuration = parse_configuration(argv)
        asyncio.run(run_server(configuration))
        return 0
    except KeyboardInterrupt:
        return 0
    except Exception as exc:
        if os.environ.get("AI_CHAT_SIDECAR_DEBUG"):
            import traceback as _tb
            with open(str(APP_ROOT / ".cache" / "wakeword-runtime" / "sidecar.err"), "a",
                      encoding="utf-8") as handle:
                _tb.print_exc(file=handle)
        print(f"AI Chat wake-word server failed: {exc}", file=sys.stderr, flush=True)
        return 1



def _dispatch() -> None:
    if "--sidecar" in sys.argv:
        sidecar_main(sys.argv[sys.argv.index("--sidecar") + 1:])
    else:
        main()


if __name__ == "__main__":
    _dispatch()
