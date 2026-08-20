#!/usr/bin/env python3
"""Clone and activate a CosyVoice zero-shot voice profile (pure Python standard library).

A voice profile is a managed directory ``.cache/models/tts/voices/profiles/<id>/``
containing three files: ``prompt.wav`` (reference audio) + ``prompt.txt``
(transcript) + ``profile.json`` (metadata), with ``.cache/models/tts/voices/active.json``
pointing to the currently active profile. ``voice_assistant.py`` reads only the
active profile at startup; changes take effect after a restart.

Two data sources:

1. HuggingFace corpus (default; no third-party packages such as datasets needed):
   Fetched row by row via the datasets-server HTTP API, with automatic discovery
   of the audio / transcript / speaker columns. Candidate audio is downloaded one
   row at a time, accepting the first row that is 3-30 seconds long, has a sample
   rate >= 16 kHz, and contains a transcript; it is then transcoded to 16 kHz mono
   PCM WAV and registered as a profile.
   Default corpus: https://huggingface.co/datasets/MatrixStudio/TTS-SCDuFSC

2. Local reference WAV: ``--reference-wav <path> --prompt-text -`` (the transcript
   is read from stdin and never appears on the command line), validated and
   registered as a profile.

Usage:
  python3 scripts/clone_tts_voice.py --consent                          # clone and activate from the default corpus
  python3 scripts/clone_tts_voice.py --dataset <id> --speaker <spk> --voice-id <id> --consent
  python3 scripts/clone_tts_voice.py --reference-wav /abs/prompt.wav --prompt-text - --voice-id <id> --consent
  python3 scripts/clone_tts_voice.py --delete --voice-id <id> --consent
  python3 scripts/clone_tts_voice.py --list

Environment variables:
  AI_CHAT_TTS_VOICES_DIR  overrides the voices directory (default .cache/models/tts/voices).
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_VOICES_DIR = APP_ROOT / ".cache" / "models" / "tts" / "voices"
VOICES_ENV = "AI_CHAT_TTS_VOICES_DIR"
DEFAULT_DATASET = "MatrixStudio/TTS-SCDuFSC"
DATASETS_SERVER = "https://datasets-server.huggingface.co"
HF_RESOLVE = "https://huggingface.co/datasets/{dataset}/resolve/{revision}/{path}"
DEFAULT_REVISION = "main"
USER_AGENT = "ai-chat-clone-tts-voice/1.0 (stdlib only)"

VOICE_SCHEMA_VERSION = 1
MIN_SAMPLE_RATE = 16_000          # minimum sample rate for reference audio (Hz)
TARGET_SAMPLE_RATE = 16_000       # canonicalization target sample rate (Hz)
MIN_DURATION_SECONDS = 3.0        # shortest allowed reference audio duration (seconds)
MAX_DURATION_SECONDS = 30.0       # longest allowed reference audio duration (seconds)
MAX_WAV_BYTES = 64 * 1024 * 1024  # reference WAV size limit
MAX_PROMPT_BYTES = 8 * 1024       # transcript UTF-8 byte limit
MAX_PROMPT_CODE_POINTS = 1_000    # transcript character count limit
MAX_JSON_BYTES = 32 * 1024 * 1024 # datasets-server JSON response size limit
MAX_AUDIO_BYTES = 128 * 1024 * 1024
HTTP_TIMEOUT_S = 60.0
AUDIO_TIMEOUT_S = 180.0

DEFAULT_MAX_ROWS = 3_000          # corpus scan row limit
DEFAULT_MAX_AUDIO = 40            # corpus candidate audio download limit
ROWS_PAGE_LENGTH = 100            # max rows per datasets-server /rows page
TEXT_PREFILTER_MAX = 200          # skip transcripts longer than this (they would exceed the duration anyway)

PROFILE_ENTRIES = ("profile.json", "prompt.txt", "prompt.wav")
VOICES_ROOT_ENTRIES = (".trash", "active.json", "profiles")

AUDIO_TYPE_NAMES = ("audio",)
AUDIO_NAME_CANDIDATES = ("audio", "wav", "speech", "sound", "audio_file", "file", "path")
TEXT_NAME_CANDIDATES = (
    "text", "transcription", "transcript", "sentence", "content", "prompt",
    "utterance", "label", "normalized_text", "raw_text", "text_normalized",
    "script", "chinese", "zh",
)
SPEAKER_NAME_CANDIDATES = (
    "speaker", "speaker_id", "spk", "speaker_name", "spk_id",
    "speaker_label", "spk_id_str", "speaker_name",
)
DURATION_NAME_CANDIDATES = (
    "duration", "duration_seconds", "duration_s", "duration_ms",
    "seconds", "length", "len",
)
TEXT_DICT_KEYS = ("text", "transcription", "transcript", "sentence", "content", "value", "label")


class CloneError(RuntimeError):
    """User-facing voice cloning error."""


class AudioFetchError(CloneError):
    """Failed to fetch audio for a single corpus row (row-level issue; skip the row and keep scanning)."""


# ---- Basic validation ----

def is_safe_voice_id(value: object) -> bool:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}", value):
        return False
    if value.endswith("."):
        return False
    windows_base = value.split(".", 1)[0].upper()
    return not re.match(r"^(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])$", windows_base)


def require_voice_id(value: object) -> str:
    if not is_safe_voice_id(value):
        raise CloneError("--voice-id 必须是跨平台安全的 1-64 字符 ASCII ID，且不能是 Windows 设备名。")
    return str(value)


def sanitize_dataset_id(dataset: str) -> str:
    """Turn a dataset ID into a safe profile ID (take the last segment, keep only alphanumerics and hyphens)."""
    tail = dataset.rsplit("/", 1)[-1]
    cleaned = re.sub(r"[^A-Za-z0-9]+", "-", tail).strip("-").lower()
    return cleaned or "voice"


def validate_prompt_text(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CloneError("逐字稿必须是非空文本。")
    if len(value) > MAX_PROMPT_CODE_POINTS or len(value.encode("utf-8")) > MAX_PROMPT_BYTES:
        raise CloneError(
            f"逐字稿不能超过 {MAX_PROMPT_CODE_POINTS} 个字符或 {MAX_PROMPT_BYTES} 字节 UTF-8。"
        )
    for character in value:
        code_point = ord(character)
        if (code_point < 0x20 and code_point not in (0x09, 0x0A, 0x0D)) or 0x7F <= code_point <= 0x9F:
            raise CloneError("逐字稿包含不支持的不可见控制字符。")
    return value.strip()


def read_prompt_text_stdin() -> str:
    chunks = []
    total = 0
    while True:
        chunk = os.read(0, 4096)
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_PROMPT_BYTES:
            raise CloneError(f"stdin 逐字稿不能超过 {MAX_PROMPT_BYTES} 字节 UTF-8。")
        chunks.append(chunk)
    try:
        return validate_prompt_text(b"".join(chunks).decode("utf-8"))
    except UnicodeDecodeError:
        raise CloneError("stdin 逐字稿必须是合法 UTF-8。") from None


# ---- Filesystem utilities (no symlink following, atomic writes, directory fsync) ----

def is_real_directory(path: Path) -> bool:
    try:
        info = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISDIR(info.st_mode) and not stat.S_ISLNK(info.st_mode)


def is_regular_file(path: Path) -> bool:
    try:
        info = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISREG(info.st_mode) and not stat.S_ISLNK(info.st_mode)


def require_directory(path: Path, label: str) -> Path:
    if not is_real_directory(path):
        raise CloneError(f"{label} 必须是真实目录（不允许符号链接）: {path}")
    return path


def ensure_private_directory(path: Path) -> Path:
    if not path.exists():
        path.mkdir(parents=True, mode=0o700)
    require_directory(path, "目录")
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass
    return path


def fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        pass
    finally:
        os.close(descriptor)


def write_atomic_file(target: Path, contents: str, mode: int = 0o600) -> None:
    parent = target.parent
    temporary = parent / f".{target.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    descriptor = None
    try:
        data = contents.encode("utf-8")
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
        view = memoryview(data)
        while view:
            written = os.write(descriptor, view)
            view = view[written:]
        os.fchmod(descriptor, mode)
        os.fsync(descriptor)
        os.close(descriptor)
        descriptor = None
        os.rename(temporary, target)
        fsync_directory(parent)
    finally:
        if descriptor is not None:
            os.close(descriptor)
        if temporary.exists():
            temporary.unlink(missing_ok=True)


def write_atomic_json(target: Path, value: dict[str, object]) -> None:
    write_atomic_file(target, f"{json.dumps(value, indent=2, ensure_ascii=False)}\n")


def read_json_file(path: Path, label: str) -> dict[str, object]:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, ValueError):
        raise CloneError(f"{label} 不是有效 JSON: {path}") from None
    if not isinstance(value, dict):
        raise CloneError(f"{label} 必须是 JSON 对象: {path}")
    return value


# ---- WAV parsing and probing (pure standard library) ----

def parse_wav_bytes(
    data: bytes,
    label: str,
    *,
    enforce_duration: bool = True,
    enforce_min_rate: bool = True,
) -> dict[str, object]:
    """Parse RIFF/WAVE, returning format and duration; raise CloneError when the conventions are not met."""
    if len(data) < 44:
        raise CloneError(f"{label} 不是合法 WAV（文件过短）。")
    if data[0:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise CloneError(f"{label} 必须是 RIFF/WAVE 文件。")
    if int.from_bytes(data[4:8], "little") + 8 != len(data):
        raise CloneError(f"{label} RIFF 长度与文件大小不一致。")

    fmt: dict[str, int] | None = None
    data_size: int | None = None
    offset = 12
    while offset + 8 <= len(data):
        chunk_id = data[offset:offset + 4]
        chunk_size = int.from_bytes(data[offset + 4:offset + 8], "little")
        payload = offset + 8
        padded_end = payload + chunk_size + (chunk_size % 2)
        if padded_end > len(data):
            raise CloneError(f"{label} 包含越界的 chunk。")
        if chunk_id == b"fmt ":
            if fmt is not None:
                raise CloneError(f"{label} 包含多个 fmt chunk。")
            if chunk_size < 16:
                raise CloneError(f"{label} fmt chunk 过短。")
            block = data[payload:payload + min(chunk_size, 40)]
            encoding = int.from_bytes(block[0:2], "little")
            channels = int.from_bytes(block[2:4], "little")
            sample_rate = int.from_bytes(block[4:8], "little")
            byte_rate = int.from_bytes(block[8:12], "little")
            block_align = int.from_bytes(block[12:14], "little")
            bits_per_sample = int.from_bytes(block[14:16], "little")
            if encoding == 0xFFFE:
                if chunk_size < 40 or int.from_bytes(block[16:18], "little") < 22:
                    raise CloneError(f"{label} 的 extensible 格式不完整。")
                guid_tail = bytes.fromhex("00001000800000aa00389b71")
                if block[28:40] != guid_tail:
                    raise CloneError(f"{label} 的 extensible 子格式不受支持。")
                encoding = int.from_bytes(block[24:28], "little")
            if encoding not in (1, 3):
                raise CloneError(f"{label} 必须包含整数 PCM 或 IEEE 浮点采样。")
            if channels not in (1, 2):
                raise CloneError(f"{label} 必须为单声道或双声道。")
            if enforce_min_rate and sample_rate < MIN_SAMPLE_RATE:
                raise CloneError(f"{label} 采样率必须 ≥ {MIN_SAMPLE_RATE} Hz。")
            supported_bits = [8, 16, 24, 32] if encoding == 1 else [32, 64]
            if bits_per_sample not in supported_bits:
                raise CloneError(f"{label} 使用不支持的 PCM/浮点位宽。")
            if block_align != channels * (bits_per_sample // 8) or byte_rate != sample_rate * block_align:
                raise CloneError(f"{label} 块对齐或字节率不一致。")
            fmt = {
                "encoding": encoding,
                "channels": channels,
                "sampleRate": sample_rate,
                "byteRate": byte_rate,
                "blockAlign": block_align,
                "bitsPerSample": bits_per_sample,
            }
        elif chunk_id == b"data":
            if data_size is not None:
                raise CloneError(f"{label} 包含多个 data chunk。")
            if chunk_size == 0:
                raise CloneError(f"{label} 不包含音频数据。")
            data_size = chunk_size
        offset = padded_end

    if fmt is None or data_size is None:
        raise CloneError(f"{label} 必须恰好包含一个 fmt 和一个 data chunk。")
    if data_size % fmt["blockAlign"] != 0:
        raise CloneError(f"{label} 音频数据未对齐到完整采样帧。")
    duration = data_size / fmt["byteRate"]
    if enforce_duration and not (
        MIN_DURATION_SECONDS <= duration <= MAX_DURATION_SECONDS
    ):
        raise CloneError(
            f"{label} 时长必须在 {MIN_DURATION_SECONDS:g}–{MAX_DURATION_SECONDS:g} 秒之间。"
        )
    return {
        "encoding": fmt["encoding"],
        "channels": fmt["channels"],
        "sampleRate": fmt["sampleRate"],
        "bitsPerSample": fmt["bitsPerSample"],
        "durationSeconds": duration,
        "bytes": data_size,
    }


def parse_wav_file(path: Path, label: str, **kwargs: object) -> dict[str, object]:
    try:
        data = path.read_bytes()
    except OSError as error:
        raise CloneError(f"读取 {label} 失败: {error}") from error
    return parse_wav_bytes(data, label, **kwargs)


def probe_audio(path: Path) -> tuple[float, int]:
    """Return (duration seconds, sample rate Hz); prefer the WAV header, then the system ffprobe."""
    try:
        info = parse_wav_bytes(path.read_bytes(), "音频", enforce_duration=False, enforce_min_rate=False)
        return float(info["durationSeconds"]), int(info["sampleRate"])
    except CloneError:
        pass
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise CloneError(
            "无法探测音频（既不是合法 WAV，也找不到 ffprobe）。"
            "请安装 ffmpeg（macOS: brew install ffmpeg）后重试。"
        )
    result = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=duration,sample_rate", "-of", "json", str(path)],
        capture_output=True, text=True, timeout=AUDIO_TIMEOUT_S,
    )
    if result.returncode != 0:
        raise CloneError(f"ffprobe 无法读取音频: {result.stderr.strip()[:200]}")
    try:
        streams = json.loads(result.stdout).get("streams") or []
    except ValueError:
        raise CloneError("ffprobe 输出无法解析。") from None
    if not streams:
        raise CloneError("音频文件没有可用的音轨。")
    stream = streams[0]
    try:
        duration = float(stream.get("duration") or 0.0)
        sample_rate = int(stream.get("sample_rate") or 0)
    except (TypeError, ValueError):
        raise CloneError("ffprobe 返回的时长/采样率无效。") from None
    if duration <= 0 or sample_rate <= 0:
        raise CloneError("ffprobe 返回的时长/采样率无效。")
    return duration, sample_rate


def is_canonical_prompt_wav(info: dict[str, object]) -> bool:
    """Already in the target form: 16 kHz, mono, 16-bit integer PCM."""
    return (
        info["encoding"] == 1
        and info["channels"] == 1
        and info["sampleRate"] == TARGET_SAMPLE_RATE
        and info["bitsPerSample"] == 16
    )


def convert_to_canonical_wav(source: Path, target: Path, label: str) -> dict[str, object]:
    """Transcode to a 16 kHz mono 16-bit PCM WAV with the system ffmpeg and validate the result."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise CloneError(
            f"{label} 不是 16 kHz 单声道 PCM，且找不到 ffmpeg 转码。"
            "请安装 ffmpeg（macOS: brew install ffmpeg）后重试。"
        )
    result = subprocess.run(
        [ffmpeg, "-y", "-v", "error", "-i", str(source),
         "-ac", "1", "-ar", str(TARGET_SAMPLE_RATE), "-c:a", "pcm_s16le", str(target)],
        capture_output=True, text=True, timeout=AUDIO_TIMEOUT_S,
    )
    if result.returncode != 0:
        raise CloneError(f"ffmpeg 转码失败: {result.stderr.strip()[:300]}")
    info = parse_wav_file(target, "转码后的参考音频")
    if not is_canonical_prompt_wav(info):
        raise CloneError("ffmpeg 转码结果不是 16 kHz 单声道 PCM。")
    if not (MIN_DURATION_SECONDS <= info["durationSeconds"] <= MAX_DURATION_SECONDS):
        raise CloneError(
            f"参考音频时长 {info['durationSeconds']:.2f}s 不在 "
            f"{MIN_DURATION_SECONDS:g}–{MAX_DURATION_SECONDS:g}s 范围内。"
        )
    return info


def prepare_prompt_wav(source: Path, target: Path, label: str) -> dict[str, object]:
    """Write candidate audio to disk as the profile's prompt.wav (16 kHz mono PCM preferred)."""
    info = parse_wav_file(source, label, enforce_duration=True, enforce_min_rate=True)
    if is_canonical_prompt_wav(info):
        shutil.copyfile(source, target)
    else:
        converted = convert_to_canonical_wav(source, target, label)
        info = converted
    return info


# ---- Managed voices directory ----

def resolve_voices_dir(explicit: str | None) -> Path:
    if explicit is not None:
        value = explicit
    else:
        value = os.environ.get(VOICES_ENV, "").strip()
    if value:
        path = Path(value).expanduser().resolve()
    else:
        path = DEFAULT_VOICES_DIR
    if path == path.anchor:
        raise CloneError("音色目录不能是文件系统根目录。")
    if path.name != "voices":
        raise CloneError(f"音色目录必须使用固定叶子名 \"voices\": {path}")
    return path


def initialize_voices_root(voices_dir: Path) -> Path:
    if not voices_dir.exists():
        ensure_private_directory(voices_dir)
    require_directory(voices_dir, "音色目录")
    for entry in os.listdir(voices_dir):
        if entry not in VOICES_ROOT_ENTRIES:
            raise CloneError(f"音色目录包含不支持的条目: {entry}")
        candidate = voices_dir / entry
        if entry == "active.json":
            if not is_regular_file(candidate):
                raise CloneError("active.json 必须是常规文件（不允许符号链接）。")
        elif not is_real_directory(candidate):
            raise CloneError(f"音色目录子项 {entry} 必须是真实目录。")
    profiles_dir = voices_dir / "profiles"
    if profiles_dir.exists():
        require_directory(profiles_dir, "profiles 目录")
    return voices_dir


def read_active_marker(voices_dir: Path) -> dict[str, object] | None:
    marker_path = voices_dir / "active.json"
    if not marker_path.exists():
        return None
    if not is_regular_file(marker_path):
        raise CloneError("active.json 必须是常规文件（不允许符号链接）。")
    marker = read_json_file(marker_path, "active.json")
    if marker.get("schemaVersion") != VOICE_SCHEMA_VERSION:
        raise CloneError("active.json 的 schemaVersion 不受支持。")
    require_voice_id(marker.get("voiceId"))
    return marker


def validate_profile(profile_dir: Path, expected_voice_id: str) -> dict[str, object]:
    require_directory(profile_dir, "音色 profile")
    entries = sorted(os.listdir(profile_dir))
    if json.dumps(entries) != json.dumps(sorted(PROFILE_ENTRIES)):
        raise CloneError(
            f"音色 profile 必须恰好包含 {', '.join(sorted(PROFILE_ENTRIES))}: {profile_dir}"
        )
    marker = read_json_file(profile_dir / "profile.json", "profile.json")
    if marker.get("schemaVersion") != VOICE_SCHEMA_VERSION:
        raise CloneError("profile.json 的 schemaVersion 不受支持。")
    if marker.get("voiceId") != expected_voice_id:
        raise CloneError("profile.json 的 voiceId 与目录名不一致。")
    if marker.get("consent") is not True:
        raise CloneError("profile.json 缺少 consent 授权标记。")
    if marker.get("referenceWav") != "prompt.wav" or marker.get("promptText") != "prompt.txt":
        raise CloneError("profile.json 未按固定契约指向 prompt.wav / prompt.txt。")
    source = marker.get("source")
    if source is not None and not isinstance(source, dict):
        raise CloneError("profile.json 的 source 必须是 JSON 对象。")

    prompt_path = profile_dir / "prompt.txt"
    if not is_regular_file(prompt_path):
        raise CloneError("prompt.txt 必须是常规文件。")
    validate_prompt_text(prompt_path.read_text(encoding="utf-8"))

    wave_path = profile_dir / "prompt.wav"
    if not is_regular_file(wave_path):
        raise CloneError("prompt.wav 必须是常规文件。")
    wave_info = parse_wav_file(wave_path, "prompt.wav")
    return marker


def unique_trash_target(trash_dir: Path, voice_id: str) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%S-%f") + "Z"
    return trash_dir / f"{voice_id}-deleted-{stamp}-{uuid.uuid4().hex}"


# ---- HuggingFace datasets-server client (pure standard library) ----

def http_bytes(url: str, max_bytes: int, label: str, timeout_s: float = HTTP_TIMEOUT_S) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            status = getattr(response, "status", 200)
            if status != 200:
                raise CloneError(f"{label}: HTTP {status}")
            chunks: list[bytes] = []
            total = 0
            while True:
                chunk = response.read(64 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise CloneError(f"{label}: 响应超过 {max_bytes} 字节上限。")
                chunks.append(chunk)
            return b"".join(chunks)
    except urllib.error.HTTPError as error:
        body = error.read(300).decode("utf-8", "replace")
        raise CloneError(f"{label}: HTTP {error.code} {body}") from error
    except urllib.error.URLError as error:
        raise CloneError(f"{label}: 无法连接 {url}（{error.reason}）。") from error
    except (TimeoutError, socket.timeout):
        raise CloneError(f"{label}: 请求超时。") from None


def http_json(url: str, label: str) -> dict[str, object]:
    data = http_bytes(url, MAX_JSON_BYTES, label)
    try:
        value = json.loads(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise CloneError(f"{label}: 返回的不是合法 JSON。") from None
    if not isinstance(value, dict):
        raise CloneError(f"{label}: 返回的不是 JSON 对象。")
    return value


def datasets_url(endpoint: str, params: dict[str, object]) -> str:
    return f"{DATASETS_SERVER}/{endpoint}?{urllib.parse.urlencode(params)}"


def fetch_splits(dataset: str) -> list[dict[str, object]]:
    payload = http_json(datasets_url("splits", {"dataset": dataset}), f"语料 {dataset} splits")
    splits = payload.get("splits")
    if not isinstance(splits, list):
        raise CloneError(f"语料 {dataset} 的 splits 响应格式异常。")
    return [entry for entry in splits if isinstance(entry, dict)]


def pick_config_split(
    splits: list[dict[str, object]], config_arg: str | None, split_arg: str | None
) -> tuple[str, str, int | None]:
    if not splits:
        raise CloneError(
            "语料在 datasets-server 没有可用 split（可能未转换为 parquet 或已受限）。"
            "可改用 --reference-wav 本地模式。"
        )
    configs = sorted({str(entry["config"]) for entry in splits if "config" in entry})
    config = config_arg if config_arg is not None else (configs[0] if configs else "default")
    available = [entry for entry in splits if str(entry.get("config")) == config]
    if not available:
        raise CloneError(f"语料 config \"{config}\" 不存在，可选: {configs}。")
    if split_arg is not None:
        matched = next(
            (entry for entry in available if str(entry.get("split")) == split_arg), None
        )
        if matched is None:
            raise CloneError(
                f"语料 split \"{split_arg}\" 不存在，可选: "
                f"{[str(entry.get('split')) for entry in available]}。"
            )
    else:
        matched = available[0]
    num_examples = matched.get("num_examples")
    return config, str(matched["split"]), int(num_examples) if isinstance(num_examples, int) else None


def fetch_features(dataset: str, config: str, split: str) -> list[dict[str, object]]:
    payload = http_json(
        datasets_url("first-rows", {"dataset": dataset, "config": config, "split": split}),
        f"语料 {dataset} 特征",
    )
    features = payload.get("features")
    if not isinstance(features, list):
        raise CloneError(f"语料 {dataset} 的 first-rows 响应缺少 features。")
    return [entry for entry in features if isinstance(entry, dict)]


def feature_type_name(feature: dict[str, object]) -> str:
    feature_type = feature.get("type")
    if isinstance(feature_type, dict):
        return str(feature_type.get("_type") or feature_type.get("type") or "")
    return str(feature_type or "")


def discover_columns(
    features: list[dict[str, object]], *, require_speaker: bool
) -> dict[str, str | None]:
    """Locate the audio / transcript / speaker / duration columns from datasets-server features."""
    by_name: dict[str, str] = {}
    for feature in features:
        name = feature.get("name")
        if isinstance(name, str) and name:
            by_name[name] = feature_type_name(feature)

    audio: str | None = None
    for name, feature_type in by_name.items():
        if feature_type in AUDIO_TYPE_NAMES:
            audio = name
            break
    if audio is None:
        for candidate in AUDIO_NAME_CANDIDATES:
            if candidate in by_name:
                audio = candidate
                break

    text: str | None = None
    for candidate in TEXT_NAME_CANDIDATES:
        if candidate in by_name and by_name[candidate] not in AUDIO_TYPE_NAMES:
            text = candidate
            break
    if text is None:
        for name in by_name:
            if by_name[name] == "string" and name != audio:
                text = name
                break

    speaker: str | None = None
    for candidate in SPEAKER_NAME_CANDIDATES:
        if candidate in by_name:
            speaker = candidate
            break

    duration: str | None = None
    for candidate in DURATION_NAME_CANDIDATES:
        if candidate in by_name:
            duration = candidate
            break

    if audio is None:
        raise CloneError(
            "未能从语料中识别音频列（期望 Audio 类型或 audio/wav/file 等命名）。"
            "请检查数据集卡片，或改用 --reference-wav 本地模式。"
        )
    if text is None:
        raise CloneError(
            "未能从语料中识别逐字稿列（期望 text/transcription/sentence 等命名）。"
            "请检查数据集卡片，或改用 --reference-wav 本地模式。"
        )
    if require_speaker and speaker is None:
        raise CloneError(
            "指定了 --speaker，但语料中没有可识别的说话人列"
            "（speaker/speaker_id/spk 等）。"
        )
    return {"audio": audio, "text": text, "speaker": speaker, "duration": duration}


def fetch_rows(
    dataset: str, config: str, split: str, offset: int, length: int
) -> tuple[list[dict[str, object]], int]:
    payload = http_json(
        datasets_url("rows", {
            "dataset": dataset, "config": config, "split": split,
            "offset": offset, "length": length,
        }),
        f"语料 {dataset} 行",
    )
    rows = payload.get("rows")
    if not isinstance(rows, list):
        raise CloneError(f"语料 {dataset} 的 rows 响应缺少 rows。")
    num_rows_total = payload.get("num_rows_total")
    total = int(num_rows_total) if isinstance(num_rows_total, int) else 0
    return [entry for entry in rows if isinstance(entry, dict)], total


def extract_text(cell: object) -> str | None:
    if isinstance(cell, str):
        return cell.strip() or None
    if isinstance(cell, dict):
        for key in TEXT_DICT_KEYS:
            value = cell.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return None


def row_speaker(cell: object) -> str | None:
    if isinstance(cell, str):
        return cell.strip() or None
    if isinstance(cell, dict):
        for key in ("speaker", "id", "name", "value"):
            value = cell.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return None


def duration_hint(cell: object, column: str) -> float | None:
    if isinstance(cell, bool) or not isinstance(cell, (int, float)):
        return None
    value = float(cell)
    if value <= 0 or value != value or value == float("inf"):
        return None
    return value / 1000.0 if "ms" in column.lower() else value


def fetch_row_audio(
    dataset: str, config: str, split: str, row_idx: int, column: str, cell: object
) -> bytes:
    """Fetch audio bytes for a single row using several strategies; row-level failures raise AudioFetchError."""
    url_candidates: list[str] = []
    if isinstance(cell, list):
        # datasets-server often returns [{"src": "<signed url>", "type": "audio/wav"}] for Audio columns
        for item in cell:
            if not isinstance(item, dict):
                continue
            for key in ("src", "url", "path"):
                value = item.get(key)
                if isinstance(value, str) and value.startswith(("http://", "https://")):
                    url_candidates.append(value)
    elif isinstance(cell, dict):
        raw_bytes = cell.get("bytes")
        if isinstance(raw_bytes, str):
            try:
                return base64.b64decode(raw_bytes)
            except (ValueError, TypeError):
                raise AudioFetchError(f"第 {row_idx} 行音频 bytes 不是合法 base64。") from None
        if isinstance(raw_bytes, (bytes, bytearray)):
            return bytes(raw_bytes)
        for key in ("path", "src", "url"):
            value = cell.get(key)
            if isinstance(value, str) and value.startswith(("http://", "https://")):
                url_candidates.append(value)
    elif isinstance(cell, str) and cell.startswith(("http://", "https://")):
        url_candidates.append(cell)

    for url in url_candidates:
        try:
            return http_bytes(url, MAX_AUDIO_BYTES, f"第 {row_idx} 行音频", AUDIO_TIMEOUT_S)
        except CloneError as error:
            print(f"[clone] 第 {row_idx} 行音频 URL 下载失败，尝试其他来源: {error}", file=sys.stderr)

    url = datasets_url("audio", {
        "dataset": dataset, "config": config, "split": split,
        "row": row_idx, "column": column, "format": "wav",
    })
    try:
        return http_bytes(url, MAX_AUDIO_BYTES, f"第 {row_idx} 行音频", AUDIO_TIMEOUT_S)
    except CloneError as error:
        raise AudioFetchError(str(error)) from error


def build_source_meta(
    kind: str, *, dataset: str | None = None, config: str | None = None,
    split: str | None = None, row: int | None = None, speaker: str | None = None,
    audio_url: str | None = None, path: str | None = None, converted: bool = False,
) -> dict[str, object]:
    if kind == "huggingface-dataset":
        return {
            "kind": kind,
            "dataset": dataset,
            "config": config,
            "split": split,
            "row": row,
            "speaker": speaker,
            "audioUrl": audio_url,
        }
    return {"kind": kind, "path": path, "converted": converted}


# ---- Profile create / delete / list ----

def create_profile(
    voices_dir: Path,
    voice_id: str,
    prompt_wav: Path,
    prompt_text: str,
    source: dict[str, object],
    consented_at: str,
) -> Path:
    profiles_dir = voices_dir / "profiles"
    ensure_private_directory(profiles_dir)
    profile_dir = profiles_dir / voice_id
    if profile_dir.exists():
        raise CloneError(
            f"音色 profile {voice_id} 已存在；如需替换请先 --delete。"
        )

    staging = Path(tempfile.mkdtemp(prefix=".profile-create-", dir=profiles_dir))
    try:
        os.chmod(staging, 0o700)
        shutil.copyfile(prompt_wav, staging / "prompt.wav")
        os.chmod(staging / "prompt.wav", 0o600)
        write_atomic_file(staging / "prompt.txt", prompt_text + "\n")
        write_atomic_json(staging / "profile.json", {
            "schemaVersion": VOICE_SCHEMA_VERSION,
            "voiceId": voice_id,
            "consent": True,
            "consentedAt": consented_at,
            "referenceWav": "prompt.wav",
            "promptText": "prompt.txt",
            "source": source,
        })
        validate_profile(staging, voice_id)
        os.rename(staging, profile_dir)
        fsync_directory(profiles_dir)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        raise

    write_atomic_json(voices_dir / "active.json", {
        "schemaVersion": VOICE_SCHEMA_VERSION,
        "voiceId": voice_id,
    })
    validate_profile(profile_dir, voice_id)
    read_active_marker(voices_dir)
    return profile_dir


def delete_profile(voices_dir: Path, voice_id: str) -> dict[str, bool]:
    profiles_dir = voices_dir / "profiles"
    require_directory(profiles_dir, "profiles 目录")
    profile_dir = profiles_dir / voice_id
    if not profile_dir.exists():
        raise CloneError(f"音色 profile {voice_id} 不存在。")
    validate_profile(profile_dir, voice_id)

    active = read_active_marker(voices_dir)
    trash_dir = voices_dir / ".trash"
    ensure_private_directory(trash_dir)
    trash_target = unique_trash_target(trash_dir, voice_id)
    os.rename(profile_dir, trash_target)
    active_moved = False
    try:
        if active is not None and active.get("voiceId") == voice_id:
            os.rename(voices_dir / "active.json", trash_target / "active.json")
            active_moved = True
        fsync_directory(profiles_dir)
        fsync_directory(trash_dir)
        fsync_directory(voices_dir)
    except Exception:
        if active_moved:
            os.rename(trash_target / "active.json", voices_dir / "active.json")
        os.rename(trash_target, profile_dir)
        raise
    try:
        for entry in os.listdir(trash_target):
            (trash_target / entry).unlink()
        os.rmdir(trash_target)
        if len(os.listdir(trash_dir)) == 0:
            os.rmdir(trash_dir)
    except OSError:
        pass
    return {"activeRemoved": active_moved}


def list_profiles(voices_dir: Path) -> list[dict[str, object]]:
    profiles_dir = voices_dir / "profiles"
    active = read_active_marker(voices_dir)
    active_id = active.get("voiceId") if active is not None else None
    result: list[dict[str, object]] = []
    if not profiles_dir.exists():
        return result
    require_directory(profiles_dir, "profiles 目录")
    for entry in sorted(os.listdir(profiles_dir)):
        if not is_safe_voice_id(entry):
            continue
        profile_dir = profiles_dir / entry
        if not is_real_directory(profile_dir):
            continue
        duration: float | None = None
        try:
            info = parse_wav_file(
                profile_dir / "prompt.wav", "prompt.wav",
                enforce_duration=False, enforce_min_rate=False,
            )
            duration = float(info["durationSeconds"])
        except CloneError:
            pass
        result.append({
            "voiceId": entry,
            "active": entry == active_id,
            "durationSeconds": duration,
        })
    return result


# ---- Data sources (local reference / HuggingFace corpus) ----

def build_from_reference(
    voices_dir: Path, args: argparse.Namespace, reference_wav: Path
) -> tuple[Path, str, dict[str, object], str]:
    if not reference_wav.is_absolute():
        reference_wav = reference_wav.resolve()
    require_directory(reference_wav.parent, "参考 WAV 所在目录")
    if not is_regular_file(reference_wav):
        raise CloneError(f"--reference-wav 必须是常规文件: {reference_wav}")
    if reference_wav.suffix.lower() != ".wav":
        raise CloneError("--reference-wav 必须指向 .wav 文件。")
    if reference_wav.stat().st_size > MAX_WAV_BYTES:
        raise CloneError(f"参考 WAV 不能超过 {MAX_WAV_BYTES} 字节。")

    prompt_text = read_prompt_text_stdin()

    work_dir = Path(tempfile.mkdtemp(prefix="clone-tts-voice-"))
    try:
        prepared = work_dir / "prompt.wav"
        info = prepare_prompt_wav(reference_wav, prepared, "参考 WAV")
        converted = not is_canonical_prompt_wav(info)
        source = build_source_meta(
            "reference-wav", path=str(reference_wav), converted=converted,
        )
        voice_id = require_voice_id(args.voice_id or "my-voice")
        profile_dir = create_profile(
            voices_dir, voice_id, prepared, prompt_text, source, consented_at=args.consented_at,
        )
        return profile_dir, voice_id, source, f"本地参考 WAV {reference_wav}"
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def build_from_dataset(
    voices_dir: Path, args: argparse.Namespace
) -> tuple[Path, str, dict[str, object], str]:
    dataset = args.dataset
    print(f"[clone] 语料: https://huggingface.co/datasets/{dataset}")

    splits = fetch_splits(dataset)
    config, split, num_examples = pick_config_split(splits, args.config, args.split)
    print(f"[clone] 使用 config={config} split={split}"
          + (f"（共 {num_examples} 行）" if num_examples is not None else ""))

    features = fetch_features(dataset, config, split)
    columns = discover_columns(features, require_speaker=args.speaker is not None)
    audio_col = str(columns["audio"])
    text_col = str(columns["text"])
    print(f"[clone] 列: 音频={audio_col} 逐字稿={text_col}"
          + (f" 说话人={columns['speaker']}" if columns["speaker"] else "")
          + (f" 时长={columns['duration']}" if columns["duration"] else ""))

    work_dir = Path(tempfile.mkdtemp(prefix="clone-tts-voice-"))
    raw_path = work_dir / "candidate.raw"
    prepared = work_dir / "prompt.wav"
    selected: dict[str, object] | None = None
    scanned = 0
    downloads = 0
    offset = 0
    max_rows = args.max_rows
    max_audio = args.max_audio
    min_duration = args.min_duration
    max_duration = args.max_duration

    try:
        while scanned < max_rows:
            page_rows, total = fetch_rows(
                dataset, config, split, offset, min(ROWS_PAGE_LENGTH, max_rows - scanned)
            )
            if not page_rows:
                break
            for entry in page_rows:
                scanned += 1
                row = entry.get("row")
                row_idx = entry.get("row_idx")
                if not isinstance(row, dict) or not isinstance(row_idx, int):
                    continue
                truncated = entry.get("truncated_cells")
                if isinstance(truncated, list) and text_col in truncated:
                    continue

                text = extract_text(row.get(text_col))
                if not text or len(text) < 2 or len(text) > TEXT_PREFILTER_MAX:
                    continue

                if args.speaker is not None:
                    speaker_value = row_speaker(row.get(str(columns["speaker"])))
                    if speaker_value != args.speaker:
                        continue

                duration_col = columns["duration"]
                if duration_col is not None:
                    hint = duration_hint(row.get(str(duration_col)), str(duration_col))
                    if hint is not None and not (min_duration <= hint <= max_duration):
                        continue

                if downloads >= max_audio:
                    raise CloneError(
                        f"扫描了 {scanned} 行、下载了 {max_audio} 条候选仍未找到符合条件"
                        f"（时长 {min_duration:g}–{max_duration:g}s、采样率 ≥ {MIN_SAMPLE_RATE} Hz）"
                        f"的样本。可用 --max-rows/--max-audio 扩大范围，或 --min-duration/--max-duration"
                        " 调整时长要求。"
                    )
                downloads += 1
                try:
                    audio_bytes = fetch_row_audio(
                        dataset, config, split, row_idx, audio_col, row.get(audio_col)
                    )
                except AudioFetchError as error:
                    print(f"[clone] 跳过第 {row_idx} 行（音频获取失败: {error}）", file=sys.stderr)
                    continue
                raw_path.write_bytes(audio_bytes)
                try:
                    duration, sample_rate = probe_audio(raw_path)
                except CloneError as error:
                    print(f"[clone] 跳过第 {row_idx} 行（{error}）", file=sys.stderr)
                    continue
                if not (min_duration <= duration <= max_duration):
                    continue
                if sample_rate < MIN_SAMPLE_RATE:
                    continue
                try:
                    prepare_prompt_wav(raw_path, prepared, f"第 {row_idx} 行音频")
                except CloneError as error:
                    print(f"[clone] 跳过第 {row_idx} 行（转码失败: {error}）", file=sys.stderr)
                    continue
                selected = {
                    "row": row_idx,
                    "text": text,
                    "speaker": (
                        row_speaker(row.get(str(columns["speaker"])))
                        if columns["speaker"] else None
                    ),
                    "audioUrl": datasets_url("audio", {
                        "dataset": dataset, "config": config, "split": split,
                        "row": row_idx, "column": audio_col, "format": "wav",
                    }),
                }
                print(
                    f"[clone] 选中第 {row_idx} 行: {duration:.1f}s / {sample_rate} Hz"
                    f" -> {TARGET_SAMPLE_RATE} Hz 单声道 PCM"
                )
                break
            if selected is not None:
                break
            offset += len(page_rows)
            if total and offset >= total:
                break
        if selected is None:
            raise CloneError(
                f"扫描了 {scanned} 行、下载了 {downloads} 条候选，未找到符合条件"
                f"（时长 {min_duration:g}–{max_duration:g}s、采样率 ≥ {MIN_SAMPLE_RATE} Hz、含逐字稿）"
                "的样本。请尝试 --speaker 过滤、扩大 --max-rows/--max-audio 或改用 --reference-wav。"
            )
    finally:
        if selected is None:
            shutil.rmtree(work_dir, ignore_errors=True)

    source = build_source_meta(
        "huggingface-dataset",
        dataset=dataset, config=config, split=split,
        row=int(selected["row"]),
        speaker=selected["speaker"],
        audio_url=str(selected["audioUrl"]),
    )
    voice_id = require_voice_id(args.voice_id or sanitize_dataset_id(dataset))
    try:
        profile_dir = create_profile(
            voices_dir, voice_id, prepared, str(selected["text"]), source,
            consented_at=args.consented_at,
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    return (
        profile_dir, voice_id, source,
        f"HuggingFace 语料 {dataset}（config={config} split={split} row={selected['row']}）",
    )


# ---- CLI ----

def parse_arguments(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="clone_tts_voice.py",
        description="克隆并激活 CosyVoice 零样本音色 profile（默认数据源: "
                    "HuggingFace 语料 MatrixStudio/TTS-SCDuFSC）。",
    )
    parser.add_argument("--dataset", default=DEFAULT_DATASET, metavar="ID",
                        help=f"HuggingFace 语料 ID（默认 {DEFAULT_DATASET}）")
    parser.add_argument("--config", metavar="NAME", help="语料 config（默认取第一个）")
    parser.add_argument("--split", metavar="NAME", help="语料 split（默认取第一个）")
    parser.add_argument("--speaker", metavar="ID", help="按说话人列过滤（可选）")
    parser.add_argument("--reference-wav", metavar="PATH", help="本地参考 WAV（PCM，≥16 kHz，3–30 秒）")
    parser.add_argument("--prompt-text", metavar="-", help="逐字稿，仅接受 \"-\"（从 stdin 读取）")
    parser.add_argument("--voice-id", metavar="ID",
                        help="profile ID（默认: 语料模式取语料名，参考模式 my-voice）")
    parser.add_argument("--min-duration", type=float, default=MIN_DURATION_SECONDS,
                        help=f"参考音频最短时长秒（默认 {MIN_DURATION_SECONDS:g}）")
    parser.add_argument("--max-duration", type=float, default=MAX_DURATION_SECONDS,
                        help=f"参考音频最长时长秒（默认 {MAX_DURATION_SECONDS:g}）")
    parser.add_argument("--max-rows", type=int, default=DEFAULT_MAX_ROWS,
                        help=f"语料扫描行数上限（默认 {DEFAULT_MAX_ROWS}）")
    parser.add_argument("--max-audio", type=int, default=DEFAULT_MAX_AUDIO,
                        help=f"语料候选音频下载上限（默认 {DEFAULT_MAX_AUDIO}）")
    parser.add_argument("--voices-dir", metavar="PATH",
                        help="音色目录覆盖（或环境变量 AI_CHAT_TTS_VOICES_DIR）")
    parser.add_argument("--consent", action="store_true",
                        help="确认你有权使用该声音（语料/录音须已获授权）")
    parser.add_argument("--delete", action="store_true", help="删除一个 profile")
    parser.add_argument("--list", action="store_true", help="列出已有 profile")
    args = parser.parse_args(argv)

    if args.min_duration <= 0 or args.max_duration <= args.min_duration or args.max_duration > 600:
        parser.error("--min-duration/--max-duration 必须满足 0 < min < max ≤ 600")
    if args.max_rows < 1 or args.max_audio < 1:
        parser.error("--max-rows 与 --max-audio 必须 >= 1")

    uses_reference = args.reference_wav is not None or args.prompt_text is not None
    if uses_reference:
        if args.reference_wav is None or args.prompt_text != "-":
            parser.error("本地模式必须同时提供 --reference-wav <路径> 与 --prompt-text -")

    if args.list:
        if args.delete or uses_reference:
            parser.error("--list 不能与其他操作参数组合")
        return args
    if args.delete:
        if uses_reference or args.dataset != DEFAULT_DATASET or args.speaker is not None:
            parser.error("--delete 不能与克隆参数组合")
        if not args.consent:
            parser.error("--delete 需要 --consent 确认")
        require_voice_id(args.voice_id)
        return args
    if not args.consent:
        parser.error(
            "克隆音色需要 --consent 确认你有权使用该声音"
            "（语料须已获授权/许可；逐字稿与参考音频逐字一致）。"
        )
    if uses_reference:
        if args.voice_id is not None:
            require_voice_id(args.voice_id)  # the default is resolved at build time
    else:
        require_voice_id(args.voice_id or sanitize_dataset_id(args.dataset))
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_arguments(argv if argv is not None else sys.argv[1:])
    args.consented_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"

    voices_dir = resolve_voices_dir(args.voices_dir)
    initialize_voices_root(voices_dir)

    if args.list:
        profiles = list_profiles(voices_dir)
        if not profiles:
            print(f"[clone] 音色目录 {voices_dir} 下没有 profile。")
            return 0
        print(f"[clone] 音色目录 {voices_dir}:")
        for profile in profiles:
            marker = "★ 活动" if profile["active"] else "     "
            duration = profile["durationSeconds"]
            duration_text = f"{duration:.1f}s" if duration is not None else "?"
            print(f"  {marker} {profile['voiceId']}  ({duration_text})")
        return 0

    if args.delete:
        voice_id = require_voice_id(args.voice_id)
        result = delete_profile(voices_dir, voice_id)
        print(f"[clone] 音色 profile {voice_id} 已删除。")
        if result["activeRemoved"]:
            print("[clone] 活动标记已移除；TTS 将保持 fail closed，直到重新克隆并激活一个 profile。")
        print("[clone] 重启 python3 scripts/voice_assistant.py 生效。")
        return 0

    if args.reference_wav is not None:
        profile_dir, voice_id, _, source_text = build_from_reference(voices_dir, args, Path(args.reference_wav))
    else:
        profile_dir, voice_id, _, source_text = build_from_dataset(voices_dir, args)

    prompt_path = profile_dir / "prompt.txt"
    wave_info = parse_wav_file(profile_dir / "prompt.wav", "prompt.wav")
    print(f"[clone] 音色 profile {voice_id} 已创建并激活。")
    print(f"[clone]   来源: {source_text}")
    print(f"[clone]   参考音频: {profile_dir / 'prompt.wav'}"
          f"（{int(wave_info['sampleRate'])} Hz 单声道 "
          f"{int(wave_info['bitsPerSample'])} 位 PCM, {wave_info['durationSeconds']:.1f}s）")
    print(f"[clone]   逐字稿: {prompt_path}（{prompt_path.read_text(encoding='utf-8').strip()}）")
    print("[clone] 重启 python3 scripts/voice_assistant.py 生效。")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except CloneError as error:
        print(f"错误: {error}", file=sys.stderr)
        sys.exit(1)
