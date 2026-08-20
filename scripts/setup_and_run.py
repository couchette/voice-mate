#!/usr/bin/env python3
"""AI Chat voice companion - one-click setup + launch (pure Python standard library).

Runs the following steps in order: TTS model download (CrispASR binary + CosyVoice3 GGUF)
-> STT install (whisper-server + whisper.cpp model) -> voice cloning
(clone_tts_voice.py, default HuggingFace corpus MatrixStudio/TTS-SCDuFSC)
-> wake word model training (wakeword_pipeline.py) -> launch voice_assistant.py.

Each step is idempotent: steps that are already ready are skipped (status is printed only),
and when everything is ready the app starts directly.

Usage:
  python3 scripts/setup_and_run.py                      # auto-prepare and start the app
  python3 scripts/setup_and_run.py --check              # check each step's readiness only (no downloads/training)
  python3 scripts/setup_and_run.py --no-run             # prepare only, do not start the app
  python3 scripts/setup_and_run.py --skip-wakeword      # skip wake word training
  python3 scripts/setup_and_run.py --force-clone        # force re-cloning the voice
  python3 scripts/setup_and_run.py --wake-phrase 小澜   # specify the wake word phrase

Requirements: Python 3.10+ (standard library); macOS; optional system ffmpeg/ffprobe (transcoding/probing);
if the STT whisper-server binary is missing, tries `brew install whisper-cpp`.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = APP_ROOT / "scripts"
CACHE_DIR = APP_ROOT / ".cache"

TTS_DIR = Path(os.environ.get("AI_CHAT_TTS_DIR") or CACHE_DIR / "models" / "tts")
TTS_GGUF_DIR = TTS_DIR / "cstr-cosyvoice3-0.5b-2512-GGUF"
TTS_CRISPASR_DIR = TTS_DIR / "bin" / "crispasr-macos"
TTS_CRISPASR = TTS_CRISPASR_DIR / "crispasr"
VOICES_DIR = Path(os.environ.get("AI_CHAT_TTS_VOICES_DIR") or TTS_DIR / "voices")
WAKEWORD_MODELS_DIR = CACHE_DIR / "models" / "wakeword"
STT_DIR = CACHE_DIR / "stt"
STT_MARKER = STT_DIR / ".stt-ready.json"

TTS_HF_REPO = "cstr/cosyvoice3-0.5b-2512-GGUF"
TTS_REQUIRED_GGUFS = (
    "cosyvoice3-llm-q4_k.gguf",
    "cosyvoice3-flow-q8_0.gguf",
    "cosyvoice3-hift-f16.gguf",
    "cosyvoice3-s3tok-f16.gguf",
    "cosyvoice3-campplus-f16.gguf",
    "cosyvoice3-voices.gguf",
)
CRISPASR_OWNER_REPO = "CrispStrobe/CrispASR"
CRISPASR_DEFAULT_VERSION = "v0.8.29"   # matches the release asset name (crispasr-macos.tar.gz)
CRISPASR_TARBALL = "crispasr-macos.tar.gz"

WHISPER_HF_REPO = "ggerganov/whisper.cpp"
STT_DEFAULT_MODEL = "ggml-small-q5_1.bin"

DEFAULT_WAKE_PHRASE = "小澜"
DEFAULT_VOICE_ID = "tts-scdufsc"

HF_RESOLVE = "https://huggingface.co/{repo}/resolve/{revision}/{path}"
HF_TREE = "https://huggingface.co/api/models/{repo}/tree/{revision}?recursive=true"
GITHUB_DOWNLOAD = "https://github.com/{repo}/releases/download/{tag}/{asset}"
USER_AGENT = "ai-chat-setup-and-run/1.0 (stdlib only)"
HTTP_TIMEOUT_S = 60.0

MAX_MANIFEST_BYTES = 4 * 1024 * 1024


class SetupError(RuntimeError):
    """User-facing one-click setup error."""


# ---- Common utilities ----

def human_size(num: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if num < 1024 or unit == "GB":
            return f"{num:.1f} {unit}" if unit != "B" else f"{int(num)} B"
        num /= 1024
    return f"{num:.1f} GB"


def print_step(label: str) -> None:
    print(f"\n[setup] === {label} ===")


def print_status(label: str, ok: bool, detail: str = "") -> None:
    mark = "OK  " if ok else "MISS"
    text = f"[setup]   [{mark}] {label}"
    if detail:
        text += f"  {detail}"
    print(text)


def load_env(env_path: Path) -> dict[str, str]:
    """Read .env (KEY=VALUE, supports # comments and quotes), consistent with voice_assistant.py."""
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


def http_bytes(url: str, max_bytes: int, label: str, timeout_s: float = HTTP_TIMEOUT_S) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            if getattr(response, "status", 200) != 200:
                raise SetupError(f"{label}: HTTP {response.status}")
            chunks: list[bytes] = []
            total = 0
            while True:
                chunk = response.read(64 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise SetupError(f"{label}: 响应超过 {max_bytes} 字节上限。")
                chunks.append(chunk)
            return b"".join(chunks)
    except urllib.error.HTTPError as error:
        raise SetupError(f"{label}: HTTP {error.code}") from error
    except urllib.error.URLError as error:
        raise SetupError(f"{label}: 无法连接 {url}（{error.reason}）。") from error


def download_to(url: str, dest: Path, label: str, expected_size: int | None = None) -> None:
    """Download to dest with progress (write a .part file first, then rename atomically)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    print(f"[setup]   下载 {label}: {url}")
    try:
        with urllib.request.urlopen(request, timeout=HTTP_TIMEOUT_S) as response:
            if getattr(response, "status", 200) != 200:
                raise SetupError(f"下载 {label}: HTTP {response.status}")
            with open(part, "wb") as handle:
                downloaded = 0
                while True:
                    chunk = response.read(256 * 1024)
                    if not chunk:
                        break
                    handle.write(chunk)
                    downloaded += len(chunk)
                    if expected_size and downloaded % (4 * 1024 * 1024) < 256 * 1024:
                        print(
                            f"\r[setup]   {human_size(downloaded)} / {human_size(expected_size)}"
                            + (f" ({downloaded * 100 // expected_size}%)" if expected_size else ""),
                            end="", flush=True,
                        )
            if expected_size and downloaded != expected_size:
                raise SetupError(
                    f"下载 {label} 大小不符: 期望 {expected_size} 字节，实际 {downloaded} 字节。"
                )
        if expected_size:
            print()
    except Exception:
        part.unlink(missing_ok=True)
        raise
    os.replace(part, dest)
    print(f"[setup]   {label} -> {dest}（{human_size(dest.stat().st_size)}）")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def run_script(argv: list[str], label: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    print(f"[setup]   $ python3 {' '.join(argv)}")
    result = subprocess.run(
        [sys.executable] + argv,
        cwd=APP_ROOT,
        stdin=None,  # interactive sub-scripts (recording/confirmation) use the current terminal directly
    )
    if check and result.returncode != 0:
        raise SetupError(f"{label} 失败（退出码 {result.returncode}）。")
    return result


# ---- TTS: CrispASR binary + CosyVoice3 GGUF ----

def fetch_tts_manifest() -> dict[str, int]:
    """Fetch GGUF filename -> byte size from the HF tree API; on failure return an empty map (skip size validation)."""
    try:
        payload = http_bytes(HF_TREE.format(repo=TTS_HF_REPO, revision="main"), MAX_MANIFEST_BYTES, "TTS 清单")
        entries = json.loads(payload.decode("utf-8"))
    except (SetupError, ValueError, UnicodeDecodeError):
        print("[setup]   (无法获取 TTS 模型清单，跳过大小校验)", file=sys.stderr)
        return {}
    manifest: dict[str, int] = {}
    for entry in entries if isinstance(entries, list) else []:
        if isinstance(entry, dict) and isinstance(entry.get("size"), int):
            manifest[str(entry["path"])] = int(entry["size"])
    return manifest


def ensure_crispasr() -> bool:
    if TTS_CRISPASR.is_file():
        probe = subprocess.run(
            [str(TTS_CRISPASR), "--version"], capture_output=True, text=True, timeout=30,
        )
        if probe.returncode == 0:
            version = next(
                (line.strip() for line in probe.stdout.splitlines() if "version" in line.lower()),
                "?",
            )
            print_status("crispasr 二进制", True, version)
            return True
        print("[setup]   crispasr 二进制存在但无法运行，重新下载。", file=sys.stderr)
    url = GITHUB_DOWNLOAD.format(
        repo=CRISPASR_OWNER_REPO, tag=CRISPASR_DEFAULT_VERSION, asset=CRISPASR_TARBALL
    )
    temp_dir = Path(tempfile.mkdtemp(prefix="crispasr-dl-"))
    archive = temp_dir / CRISPASR_TARBALL
    try:
        download_to(url, archive, f"CrispASR {CRISPASR_DEFAULT_VERSION}（{CRISPASR_TARBALL}）")
        with tarfile.open(archive, mode="r:*") as handle:
            members = handle.getmembers()
            wanted = [m for m in members if m.name.startswith("crispasr-macos/")]
            if not any(name.endswith("/crispasr") for name in (m.name for m in wanted)):
                raise SetupError(f"{CRISPASR_TARBALL} 缺少 crispasr-macos/crispasr。")
            handle.extractall(temp_dir, members=wanted)
        extracted = temp_dir / "crispasr-macos"
        target = TTS_DIR / "bin"
        target.mkdir(parents=True, exist_ok=True)
        staging = target / "crispasr-macos.staging"
        if staging.exists():
            shutil.rmtree(staging, ignore_errors=True)
        os.rename(extracted, staging)
        for name in ("crispasr", "crispasr-quantize"):
            binary = staging / name
            if binary.exists():
                binary.chmod(binary.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        final = target / "crispasr-macos"
        if final.exists():
            shutil.rmtree(final, ignore_errors=True)
        os.rename(staging, final)
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
    probe = subprocess.run(
        [str(TTS_CRISPASR), "--version"], capture_output=True, text=True, timeout=30,
    )
    if probe.returncode != 0:
        raise SetupError("crispasr 下载后无法运行（--version 失败）。")
    print_status("crispasr 二进制", True, "已下载并验证")
    return True


def ensure_tts_ggufs() -> bool:
    TTS_GGUF_DIR.mkdir(parents=True, exist_ok=True)
    manifest = fetch_tts_manifest()
    missing = []
    for name in TTS_REQUIRED_GGUFS:
        path = TTS_GGUF_DIR / name
        expected = manifest.get(name)
        if path.is_file() and expected is not None and path.stat().st_size == expected:
            print_status(f"GGUF {name}", True, human_size(expected))
            continue
        if path.is_file() and expected is None:
            print_status(f"GGUF {name}", True, human_size(path.stat().st_size) + "（无清单，按存在处理）")
            continue
        missing.append((name, path, expected))
    for name, path, expected in missing:
        url = HF_RESOLVE.format(repo=TTS_HF_REPO, revision="main", path=urllib.parse.quote(name))
        download_to(url, path, name, expected)
        print_status(f"GGUF {name}", True, human_size(path.stat().st_size))
    return not missing


def ensure_tts() -> None:
    print_step("TTS 模型（CrispASR + CosyVoice3 GGUF）")
    ensure_crispasr()
    ensure_tts_ggufs()


# ---- STT: whisper-server + whisper.cpp model ----

def stt_ready() -> tuple[bool, str]:
    if not STT_MARKER.is_file():
        return False, "缺少 .stt-ready.json"
    try:
        marker = json.loads(STT_MARKER.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False, ".stt-ready.json 无法解析"
    server = marker.get("whisperServer")
    model_name = (marker.get("model") or {}).get("name")
    if not isinstance(server, str) or not server:
        return False, "缺少 whisperServer 字段"
    if not isinstance(model_name, str) or not model_name:
        return False, "缺少 model.name 字段"
    if not Path(server).is_file():
        return False, f"whisper-server 不存在: {server}"
    if not (STT_DIR / model_name).is_file():
        return False, f"STT 模型不存在: {model_name}"
    return True, f"{Path(server).name} + {model_name}"


def find_whisper_server(server_arg: str | None) -> str | None:
    if server_arg:
        path = Path(server_arg).expanduser()
        if path.is_file():
            return str(path)
        print(f"[setup]   --stt-server 路径不存在: {server_arg}", file=sys.stderr)
        return None
    which = shutil.which("whisper-server")
    if which:
        return which
    if sys.platform == "darwin" and shutil.which("brew"):
        print("[setup]   未找到 whisper-server，尝试 brew install whisper-cpp …")
        result = subprocess.run(["brew", "install", "whisper-cpp"], cwd=APP_ROOT)
        if result.returncode != 0:
            print("[setup]   brew install whisper-cpp 失败。", file=sys.stderr)
            return None
        return shutil.which("whisper-server")
    return None


def write_stt_marker(server: str, model_name: str, model_path: Path) -> None:
    marker = {
        "schemaVersion": 3,
        "model": {
            "name": model_name,
            "revision": "main",
            "size": model_path.stat().st_size,
            "sha256": sha256_file(model_path),
        },
        "whisperServer": server,
        "runtime": {
            "platform": sys.platform,
            "arch": "arm64" if sys.platform == "darwin" else "x86_64",
            "packages": {"whisper-cpp": "homebrew" if shutil.which("brew") else "manual"},
        },
    }
    STT_MARKER.parent.mkdir(parents=True, exist_ok=True)
    STT_MARKER.write_text(json.dumps(marker, indent=2, ensure_ascii=False) + "\n")
    os.chmod(STT_MARKER, 0o600)


def ensure_stt(stt_model: str, stt_server: str | None) -> None:
    print_step("STT（whisper-server + whisper.cpp 模型）")
    ready, detail = stt_ready()
    if ready:
        print_status("STT 已就绪", True, detail)
        return
    print_status("STT 未就绪", False, detail)

    server = find_whisper_server(stt_server)
    if server is None:
        print(
            "[setup]   未找到 whisper-server 二进制。请手动安装 whisper.cpp 后重跑，"
            "或将 whisper-server 路径放入 .cache/stt/.stt-ready.json（参考 docs/WAKE_WORD.md 与 README）。",
            file=sys.stderr,
        )
        return  # do not block later steps; the app fails closed with a missing-STT notice at startup

    model_path = STT_DIR / stt_model
    if not model_path.is_file():
        url = HF_RESOLVE.format(
            repo=WHISPER_HF_REPO, revision="main", path=urllib.parse.quote(stt_model)
        )
        expected = None
        try:
            probe = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(probe, timeout=HTTP_TIMEOUT_S) as response:
                length = response.headers.get("Content-Length")
                expected = int(length) if length and length.isdigit() else None
        except (urllib.error.URLError, OSError, ValueError):
            pass
        download_to(url, model_path, f"whisper.cpp 模型 {stt_model}", expected)
    write_stt_marker(server, stt_model, model_path)
    print_status("STT 已就绪", True, f"{Path(server).name} + {stt_model}")


# ---- Voice cloning ----

def active_profile_ready() -> tuple[bool, str]:
    if not VOICES_DIR.is_dir():
        return False, "音色目录不存在"
    try:
        marker = json.loads((VOICES_DIR / "active.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False, "active.json 缺失或无法解析"
    voice_id = marker.get("voiceId")
    if not isinstance(voice_id, str) or not voice_id:
        return False, "active.json 缺少 voiceId"
    profile = VOICES_DIR / "profiles" / voice_id
    if not (profile / "prompt.wav").is_file() or not (profile / "prompt.txt").is_file():
        return False, f"profile {voice_id} 不完整（缺 prompt.wav / prompt.txt）"
    return True, voice_id


def ensure_voice_clone(voice_id: str, force: bool) -> None:
    print_step("音色克隆（clone_tts_voice.py）")
    ready, detail = active_profile_ready()
    if ready and not force:
        print_status("活动音色已就绪", True, detail)
        return
    if ready and force:
        print_status("活动音色已就绪", False, f"{detail}（--force-clone 强制重新克隆）")
        run_script(
            [str(SCRIPTS / "clone_tts_voice.py"), "--delete", "--consent", "--voice-id", voice_id],
            "删除旧音色", check=False,
        )
    run_script(
        [str(SCRIPTS / "clone_tts_voice.py"), "--consent", "--voice-id", voice_id],
        "音色克隆",
    )
    ok, detail = active_profile_ready()
    print_status("活动音色已就绪", ok, detail)


# ---- Wake word model training ----

def wakeword_ready() -> tuple[bool, str]:
    has_base = (WAKEWORD_MODELS_DIR / "wakeword_model.onnx").is_file() or (
        WAKEWORD_MODELS_DIR / "wakeword_model.tflite"
    ).is_file()
    has_melspec = (WAKEWORD_MODELS_DIR / "melspectrogram.onnx").is_file()
    if has_base and has_melspec:
        return True, "wakeword_model + melspectrogram 已存在"
    return False, "唤醒词模型缺失"


def ensure_wakeword(wake_phrase: str, force: bool, yes: bool, device: str | None) -> None:
    print_step("唤醒词模型训练（wakeword_pipeline.py）")
    ready, detail = wakeword_ready()
    if ready and not force:
        print_status("唤醒词模型已就绪", True, detail)
        return
    if ready and force:
        print_status("唤醒词模型已就绪", False, f"{detail}（--force-wakeword 强制重训）")
    argv = [str(SCRIPTS / "wakeword_pipeline.py"), "--wake-phrase", wake_phrase]
    if yes:
        argv.append("--yes")
    if device:
        argv += ["--device", device]
    run_script(argv, "唤醒词训练")
    ok, detail = wakeword_ready()
    print_status("唤醒词模型已就绪", ok, detail)


# ---- Check mode ----

def run_check() -> int:
    print(f"[check] 平台: {sys.platform} ({'arm64' if sys.platform == 'darwin' else '?'})")
    env = load_env(APP_ROOT / ".env")
    print_status("DEEPSEEK_API_KEY", bool(env.get("DEEPSEEK_API_KEY")),
                 "已配置" if env.get("DEEPSEEK_API_KEY") else "缺少（.env）")

    print_step("TTS")
    crispasr_ok = TTS_CRISPASR.is_file()
    print_status("crispasr 二进制", crispasr_ok,
                 str(TTS_CRISPASR) if crispasr_ok else "缺失")
    manifest = fetch_tts_manifest()
    gguf_all = True
    for name in TTS_REQUIRED_GGUFS:
        path = TTS_GGUF_DIR / name
        expected = manifest.get(name)
        ok = path.is_file() and (expected is None or path.stat().st_size == expected)
        gguf_all = gguf_all and ok
        print_status(f"GGUF {name}", ok,
                     human_size(path.stat().st_size) if path.is_file() else "缺失")

    print_step("STT")
    stt_ok, stt_detail = stt_ready()
    print_status("STT", stt_ok, stt_detail)

    print_step("音色")
    voice_ok, voice_detail = active_profile_ready()
    print_status("活动音色", voice_ok, voice_detail)

    print_step("唤醒词")
    wake_ok, wake_detail = wakeword_ready()
    print_status("唤醒词模型", wake_ok, wake_detail)

    all_ok = bool(env.get("DEEPSEEK_API_KEY")) and crispasr_ok and gguf_all and stt_ok and voice_ok and wake_ok
    print()
    if all_ok:
        print("[check] 全部就绪，可直接运行: python3 scripts/setup_and_run.py")
        return 0
    print("[check] 尚有未就绪项；运行 python3 scripts/setup_and_run.py 会自动补齐。")
    return 1


# ---- CLI ----

def parse_arguments(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="setup_and_run.py",
        description="一键准备（模型下载 / 音色克隆 / 唤醒词训练）并启动 AI Chat 语音伴侣。",
    )
    parser.add_argument("--wake-phrase", default=DEFAULT_WAKE_PHRASE,
                        help=f"唤醒词口令（默认 {DEFAULT_WAKE_PHRASE}）")
    parser.add_argument("--voice-id", default=DEFAULT_VOICE_ID,
                        help=f"克隆音色的 profile ID（默认 {DEFAULT_VOICE_ID}）")
    parser.add_argument("--stt-model", default=STT_DEFAULT_MODEL,
                        help=f"whisper.cpp 模型文件名（默认 {STT_DEFAULT_MODEL}）")
    parser.add_argument("--stt-server", metavar="PATH", help="whisper-server 二进制路径（跳过 brew 探测）")
    parser.add_argument("--device", metavar="ID", help="录音设备（透传给唤醒词训练，默认 :0）")
    parser.add_argument("--force-clone", action="store_true", help="强制重新克隆音色（先删后建）")
    parser.add_argument("--force-wakeword", action="store_true", help="强制重新训练唤醒词")
    parser.add_argument("--skip-tts", action="store_true", help="跳过 TTS 模型检查/下载")
    parser.add_argument("--skip-stt", action="store_true", help="跳过 STT 检查/安装")
    parser.add_argument("--skip-clone", action="store_true", help="跳过音色克隆")
    parser.add_argument("--skip-wakeword", action="store_true", help="跳过唤醒词训练")
    parser.add_argument("--yes", action="store_true", help="训练唤醒词时自动补录不询问（透传）")
    parser.add_argument("--no-run", action="store_true", help="只准备，不启动 app")
    parser.add_argument("--check", action="store_true", help="仅检查各项就绪状态")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_arguments(argv if argv is not None else sys.argv[1:])
    if args.check:
        return run_check()

    env = load_env(APP_ROOT / ".env")
    print("[setup] AI Chat 语音伴侣 —— 一键准备 + 启动")
    print("[setup] 步骤: TTS 模型 → STT → 音色克隆 → 唤醒词训练 → 启动 app")

    if not args.skip_tts:
        ensure_tts()
    else:
        print_step("TTS 模型")
        print_status("TTS", False, "--skip-tts 已跳过")

    if not args.skip_stt:
        ensure_stt(args.stt_model, args.stt_server)
    else:
        print_step("STT")
        print_status("STT", False, "--skip-stt 已跳过")

    if not args.skip_clone:
        ensure_voice_clone(args.voice_id, args.force_clone)
    else:
        print_step("音色克隆")
        print_status("活动音色", False, "--skip-clone 已跳过")

    if not args.skip_wakeword:
        ensure_wakeword(args.wake_phrase, args.force_wakeword, args.yes, args.device)
    else:
        print_step("唤醒词模型训练")
        print_status("唤醒词模型", False, "--skip-wakeword 已跳过")

    if args.no_run:
        print("\n[setup] 准备完成（--no-run），未启动 app。运行 python3 scripts/setup_and_run.py 启动。")
        return 0

    key = env.get("DEEPSEEK_API_KEY") or ""
    if not key.strip():
        print(
            "\n[setup] 缺少 DEEPSEEK_API_KEY，未启动 app。"
            "请执行 cp .env.example .env 并填入 DEEPSEEK_API_KEY=sk-... 后重跑。",
            file=sys.stderr,
        )
        return 1

    print("\n[setup] 全部就绪，启动 voice_assistant.py …")
    os.chdir(APP_ROOT)
    os.execv(sys.executable, [sys.executable, str(SCRIPTS / "voice_assistant.py")])
    return 0  # unreachable


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SetupError as error:
        print(f"错误: {error}", file=sys.stderr)
        sys.exit(1)
