#!/usr/bin/env python3
"""Custom wake-word model pipeline: data collection → training (base model + verifier) → validation → re-recording loop.

A single self-contained script that:
1. Prepares the training environment (venv + torch/onnx/openwakeword etc., unpinned
   versions; when run with the system python it creates the venv and re-executes
   itself inside it);
2. Uses ffmpeg to record positives (wake word) / negatives (read the on-screen
   text or ambient sound) when data is insufficient or --force-record is given;
   re-recordings use appended numbering;
3. Trains the base model: AudioFeatures extracts 16×96 features + a DNN with the
   same architecture as openwakeword.train.Model, exported to
   .cache/models/wakeword/wakeword_model.onnx (single-file ONNX);
4. Trains the verifier (openwakeword.train_custom_verifier, logistic regression);
5. Validates four metrics: all positives detected / no negative false activations /
   margin / silence;
6. On failure, prints diagnostics and asks whether to re-record, looping until the
   checks pass, the user declines, or --max-rounds is reached.

Models are written to the dedicated directory .cache/models/wakeword/ (users may
replace them manually). Run:
  python3 scripts/wakeword_pipeline.py [--wake-phrase "小澜"] [--data-dir ...]
"""

from __future__ import annotations

import argparse
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import time
import wave
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = APP_ROOT / ".cache" / "wakeword-data"
DEFAULT_VENV_PYTHON = APP_ROOT / ".cache" / "wakeword-training" / "venv" / "bin" / "python"
DEFAULT_WAKE_MODELS_DIR = APP_ROOT / ".cache" / "models" / "wakeword"
DEFAULT_STAGING_DIR = APP_ROOT / ".cache" / "wakeword-training" / "round-data"
SAMPLE_RATE = 16_000
FRAME_SAMPLES = 1_280
FEATURE_FRAMES = 16
FEATURE_DIM = 96

TRAINING_DEPENDENCIES = [
    "torch", "onnx", "onnxruntime", "scipy", "scikit-learn", "tqdm",
    "requests", "ai-edge-litert", "openwakeword", "onnxscript",
]
TRAINING_IMPORTS = [
    "torch", "onnx", "onnxruntime", "scipy", "sklearn", "tqdm", "requests",
    "ai_edge_litert", "openwakeword", "onnxscript",
]

SYNTHETIC_NEGATIVES = [
    ("synthetic_silence", "silence"),
    ("synthetic_noise", "noise"),
    ("synthetic_hum", "hum"),
    ("synthetic_rustle", "rustle"),
]

NEGATIVE_READING_PROMPTS = [
    "今天天气不错，我准备去楼下买杯咖啡，顺便散散步。",
    "请问明天下午三点的会议还开吗？我需要提前准备一下材料。",
    "这台电脑运行速度还可以，就是电池不太耐用。",
    "我昨天看了一部电影，剧情很有意思，推荐给你。",
    "麻烦帮我把书桌上的那本书拿过来，谢谢。",
    "晚饭想吃什么？我可以做番茄炒蛋或者红烧排骨。",
    "周末我们一起去爬山吧，听说山顶的风景很好。",
    "这个月的水电费账单已经收到，记得及时缴纳。",
]

GUIDANCE = """\
录制指引：
  positive（唤醒词）—— 每段完整说出唤醒词（建议覆盖不同口音、距离、音量与背景噪声）。
  negative —— 按屏幕提示朗读一段文本（不含唤醒词），或录制环境噪声。
"""


class PipelineError(RuntimeError):
    """Pipeline error surfaced to the user."""


def run_checked(argv: list[str], *, capture: bool = True, timeout_s: float = 3600.0) -> str | None:
    if capture:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s)
        if result.returncode != 0:
            tail = (result.stderr or result.stdout)[-1500:]
            raise PipelineError(f"命令失败（exit {result.returncode}）: {' '.join(argv)}\n{tail}")
        return result.stdout
    result = subprocess.run(argv, timeout=timeout_s)
    if result.returncode != 0:
        raise PipelineError(f"命令失败（exit {result.returncode}）: {' '.join(argv)}")
    return None


def ensure_training_venv(venv_python: Path) -> Path:
    """Ensure the training venv exists with importable (unpinned) dependencies, installing any that are missing."""
    if not venv_python.is_file():
        print(f"创建训练环境 {venv_python.parent} …")
        subprocess.run([sys.executable, "-m", "venv", str(venv_python.parent)], check=True)
    check_code = "; ".join(f"import {name}" for name in TRAINING_IMPORTS)
    result = subprocess.run([str(venv_python), "-c", check_code], capture_output=True, text=True)
    if result.returncode != 0:
        print("安装训练依赖（torch / onnx / openwakeword 等，不锁版本）…")
        run_checked([str(venv_python), "-m", "pip", "install", "--disable-pip-version-check",
                     *TRAINING_DEPENDENCIES])
    return venv_python


def ensure_training_context(argv: list[str]) -> None:
    """If the current interpreter lacks torch (i.e. it is not the training venv), create/verify the venv and re-execute this script inside it."""
    try:
        import torch  # noqa: F401
        return
    except ImportError:
        pass
    venv_python = ensure_training_venv(DEFAULT_VENV_PYTHON)
    print(f"改用训练环境重执行: {venv_python}")
    os.execv(str(venv_python), [str(venv_python), str(Path(__file__).resolve()), *argv])


def feature_models_from_dir(models_dir: Path) -> dict[str, str]:
    """ONNX feature models from the dedicated directory (placed there manually by the user)."""
    required = {
        "melspec": models_dir / "melspectrogram.onnx",
        "embedding": models_dir / "embedding_model.onnx",
    }
    for role, path in required.items():
        if not path.is_file():
            raise PipelineError(
                f"特征模型缺失: {path}\n请将 melspectrogram.onnx / embedding_model.onnx "
                "放入专用模型目录 .cache/models/wakeword/。"
            )
    return {role: str(path) for role, path in required.items()}


# ---------------------------------------------------------------------------
# Recording (ffmpeg avfoundation)
# ---------------------------------------------------------------------------

def build_ffmpeg_argv(device: str) -> list[str]:
    return [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-f", "avfoundation", "-i", device,
        "-ar", str(SAMPLE_RATE), "-ac", "1", "-f", "s16le", "-",
    ]


def read_pcm_seconds(process: subprocess.Popen[bytes], seconds: float) -> bytes:
    assert process.stdout is not None
    total = int(seconds * SAMPLE_RATE * 2)
    data = bytearray()
    chunk_bytes = (SAMPLE_RATE // 10) * 2
    while len(data) < total:
        chunk = process.stdout.read(min(chunk_bytes, total - len(data)))
        if not chunk:
            if process.poll() is not None:
                raise PipelineError("ffmpeg 提前退出（请确认麦克风可用，或改用 --device 指定设备）。")
            time.sleep(0.02)
            continue
        data += chunk
    return bytes(data)


def write_wav(path: Path, pcm: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(SAMPLE_RATE)
        writer.writeframes(pcm)


def next_index(directory: Path) -> int:
    largest = 0
    if directory.is_dir():
        for path in directory.glob("*_*.wav"):
            stem = path.stem.rsplit("_", 1)
            if len(stem) == 2 and stem[1].isdigit():
                largest = max(largest, int(stem[1]))
    return largest + 1


def record_clip(device: str, seconds: float, out_path: Path, intro: str | None, play: bool) -> None:
    if intro:
        print(f"▶ {out_path.name}（{seconds:.0f}s）：{intro}")
    try:
        input("  按回车开始录制 …")
    except EOFError:
        raise PipelineError("无法读取输入（请直接在交互式终端运行）。") from None
    process = subprocess.Popen(
        build_ffmpeg_argv(device), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0
    )
    try:
        pcm = read_pcm_seconds(process, seconds)
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                process.kill()
    write_wav(out_path, pcm)
    print(f"✓ 已保存 {out_path}（{len(pcm) / 2 / SAMPLE_RATE:.1f}s）")
    if play:
        subprocess.run(["afplay", str(out_path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def record_round(data_dir: Path, device: str, positives: int, negatives: int,
                 append: bool, wake_phrase: str | None, play: bool) -> None:
    print(GUIDANCE)
    positive_dir = data_dir / "positive"
    negative_dir = data_dir / "negative"
    positive_start = next_index(positive_dir) if append else 1
    negative_start = next_index(negative_dir) if append else 1
    print(f"输出目录：{data_dir}（{'追加' if append else '覆盖'}模式）")
    try:
        for offset in range(positives):
            intro = f'请说出唤醒词：“{wake_phrase}”' if wake_phrase else "请说出你的唤醒词"
            record_clip(device, 3.0, positive_dir / f"positive_{positive_start + offset}.wav",
                        intro, play)
        for offset in range(negatives):
            index = negative_start + offset
            reading = NEGATIVE_READING_PROMPTS[(index - 1) % len(NEGATIVE_READING_PROMPTS)]
            record_clip(device, 8.0, negative_dir / f"negative_{index}.wav",
                        f"请朗读以下内容（不要包含唤醒词）：\n    “{reading}”", play)
    except KeyboardInterrupt:
        raise PipelineError("已中断录制。已保存的片段保留在输出目录。")


# ---------------------------------------------------------------------------
# Data preparation and feature extraction
# ---------------------------------------------------------------------------

def write_synthetic_negative(path: Path, kind: str) -> None:
    duration = 2.0
    n = int(SAMPLE_RATE * duration)
    random.seed(kind)
    if kind == "silence":
        samples = [0] * n
    elif kind == "noise":
        samples = [int(random.uniform(-1200, 1200)) for _ in range(n)]
    elif kind == "hum":
        samples = [int(400 * math.sin(2 * math.pi * 50 * i / SAMPLE_RATE)) for i in range(n)]
    elif kind == "rustle":
        samples = []
        for i in range(n):
            base = random.uniform(-250, 250)
            if random.random() < 0.002:
                base += random.uniform(-3000, 3000)
            samples.append(int(base))
    else:
        raise PipelineError(f"未知合成负样本类型: {kind}")
    write_wav(path, struct.pack(f"<{n}h", *samples))


def prepare_training_dir(data_dir: Path, staging_dir: Path, augment: bool) -> Path:
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_positive = staging_dir / "positive"
    staging_negative = staging_dir / "negative"
    staging_positive.mkdir(parents=True)
    staging_negative.mkdir(parents=True)
    positives = sorted((data_dir / "positive").glob("*.wav"))
    negatives = sorted((data_dir / "negative").glob("*.wav"))
    if not positives or not negatives:
        raise PipelineError(f"数据不完整（positive {len(positives)}，negative {len(negatives)}）。")
    for path in positives:
        shutil.copy2(path, staging_positive / path.name)
    for path in negatives:
        shutil.copy2(path, staging_negative / path.name)
    if augment:
        for name, kind in SYNTHETIC_NEGATIVES:
            write_synthetic_negative(staging_negative / f"{name}.wav", kind)
    return staging_dir


def validate_clip(path: Path) -> str | None:
    try:
        with wave.open(str(path), "rb") as reader:
            channels = reader.getnchannels()
            width = reader.getsampwidth()
            rate = reader.getframerate()
            frames = reader.getnframes()
    except (wave.Error, OSError) as error:
        return f"无法读取 {path}: {error}"
    if frames == 0:
        return f"{path} 为空（0 帧）"
    issues = []
    if channels != 1:
        issues.append(f"{channels} 声道")
    if width != 2:
        issues.append(f"{width} 字节采样宽")
    if rate != SAMPLE_RATE:
        issues.append(f"{rate} Hz")
    return f"{path} 非约定格式（16 kHz mono 16-bit）: {', '.join(issues)}" if issues else None


def extract_features(clips: list[Path], preprocessor: object):
    import numpy as np
    import scipy.io.wavfile

    features = []
    labels: list[int] = []
    for clip in clips:
        _, data = scipy.io.wavfile.read(str(clip))
        if data.ndim == 2:
            data = data[:, 0]
        data = data.astype(np.float32)
        preprocessor.reset()  # type: ignore[attr-defined]
        for start in range(0, data.shape[0] - FRAME_SAMPLES, FRAME_SAMPLES):
            window = data[start : start + FRAME_SAMPLES]
            preprocessor(window)  # type: ignore[call-arg]
            frame = preprocessor.get_features(FEATURE_FRAMES)[0]  # type: ignore[attr-defined]
            if frame.shape == (FEATURE_FRAMES, FEATURE_DIM):
                features.append(frame)
                labels.append(1 if clip.parent.name == "positive" else 0)
    if not features:
        raise PipelineError("未能从录音片段提取到任何特征窗口。")
    return np.stack(features), np.asarray(labels, dtype=np.float32)


# ---------------------------------------------------------------------------
# Base model training and export (same architecture as openwakeword.train.Model, Apache-2.0)
# ---------------------------------------------------------------------------

def build_net(layer_dim: int = 128, n_blocks: int = 1):
    import torch
    from torch import nn

    class FCNBlock(nn.Module):
        def __init__(self, dim: int) -> None:
            super().__init__()
            self.fcn_layer = nn.Linear(dim, dim)
            self.relu = nn.ReLU()
            self.layer_norm = nn.LayerNorm(dim)

        def forward(self, x):
            return self.relu(self.layer_norm(self.fcn_layer(x)))

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.flatten = nn.Flatten()
            self.layer1 = nn.Linear(FEATURE_FRAMES * FEATURE_DIM, layer_dim)
            self.relu1 = nn.ReLU()
            self.layernorm1 = nn.LayerNorm(layer_dim)
            self.blocks = nn.ModuleList([FCNBlock(layer_dim) for _ in range(n_blocks)])
            self.last_layer = nn.Linear(layer_dim, 1)
            self.last_act = nn.Sigmoid()

        def forward(self, x):
            x = self.relu1(self.layernorm1(self.layer1(self.flatten(x))))
            for block in self.blocks:
                x = block(x)
            return self.last_act(self.last_layer(x))

    return Net()


def train_base_model(data_dir: Path, staging_dir: Path, feature_models: dict[str, str],
                     model_path: Path, *, epochs: int, augment: bool, seed: int) -> None:
    import numpy as np
    import torch
    from torch import nn
    from openwakeword.utils import AudioFeatures

    training_dir = prepare_training_dir(data_dir, staging_dir, augment=augment)
    positives = sorted((training_dir / "positive").glob("*.wav"))
    negatives = sorted((training_dir / "negative").glob("*.wav"))
    for path in positives + negatives:
        warning = validate_clip(path)
        if warning:
            print(f"⚠ {warning}", file=sys.stderr)

    preprocessor = AudioFeatures(
        inference_framework="onnx",
        melspec_model_path=feature_models["melspec"],
        embedding_model_path=feature_models["embedding"],
    )
    holdout_pos = min(1, len(positives))
    holdout_neg = min(1, len(negatives))
    train_pos = positives[holdout_pos:]
    train_neg = negatives[holdout_neg:]
    val_pos = positives[:holdout_pos]
    val_neg = negatives[:holdout_neg]
    if not train_pos or not train_neg:
        raise PipelineError("训练集不足：请至少保留 1 段 positive 与 1 段 negative 用于训练。")

    X_train, y_train = extract_features(train_pos + train_neg, preprocessor)
    X_val, y_val = extract_features(val_pos + val_neg, preprocessor)
    print(f"特征窗口: 训练 {X_train.shape[0]}，验证 {X_val.shape[0]}")

    torch.manual_seed(seed)
    model = build_net()
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    loss_fn = nn.functional.binary_cross_entropy

    X = torch.from_numpy(X_train)
    y = torch.from_numpy(y_train).unsqueeze(-1)
    Xv = torch.from_numpy(X_val)
    yv = torch.from_numpy(y_val).unsqueeze(-1)

    best_accuracy = -1.0
    best_state = None
    dataset_size = X.shape[0]
    batch_size = min(32, max(1, dataset_size))
    for epoch in range(1, epochs + 1):
        permutation = torch.randperm(dataset_size)
        model.train()
        running_loss = 0.0
        for start in range(0, dataset_size, batch_size):
            indexes = permutation[start : start + batch_size]
            optimizer.zero_grad()
            loss = loss_fn(model(X[indexes]), y[indexes])
            loss.backward()
            optimizer.step()
            running_loss += float(loss) * indexes.numel()
        model.eval()
        with torch.no_grad():
            val_pred = model(Xv)
            val_accuracy = float(((val_pred >= 0.5).float() == yv).float().mean())
            val_positive_recall = float(
                ((val_pred[yv == 1] >= 0.5).float()).mean() if (yv == 1).any() else 0.0
            )
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        if epoch == 1 or epoch % 50 == 0 or epoch == epochs:
            print(f"epoch {epoch}/{epochs}: loss={running_loss / dataset_size:.4f} "
                  f"val_acc={val_accuracy:.3f} val_pos_recall={val_positive_recall:.3f}")

    if best_state is None:
        raise PipelineError("训练未产生任何有效模型。")
    model.load_state_dict(best_state)
    model.eval()
    model_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = model_path.with_suffix(".onnx.tmp")
    torch.onnx.export(
        model, torch.rand(1, FEATURE_FRAMES, FEATURE_DIM), str(temporary),
        input_names=["input"], output_names=["output"], opset_version=11, dynamic_axes=None,
    )
    import onnx

    loaded = onnx.load(str(temporary))
    onnx.save_model(loaded, str(model_path), save_as_external_data=False)
    temporary.unlink(missing_ok=True)
    Path(str(temporary) + ".data").unlink(missing_ok=True)


def validate_onnx(path: Path) -> None:
    import numpy as np
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inputs = session.get_inputs()
    outputs = session.get_outputs()
    if len(inputs) != 1 or inputs[0].type != "tensor(float)":
        raise PipelineError("导出的 ONNX 输入类型不符合 openWakeWord 约定")
    shape = list(inputs[0].shape)
    if len(shape) != 3 or shape[-1] != FEATURE_DIM:
        raise PipelineError(f"导出的 ONNX 输入形状不符合 [batch, frames, 96]: {shape}")
    if len(outputs) != 1 or outputs[0].type != "tensor(float)":
        raise PipelineError("导出的 ONNX 输出不符合 openWakeWord 约定")
    frames = int(shape[1]) if isinstance(shape[1], int) else FEATURE_FRAMES
    result = session.run(None, {inputs[0].name: np.zeros((1, frames, FEATURE_DIM), dtype=np.float32)})[0]
    if result.shape != (1, 1) or not np.isfinite(result).all() or not ((result >= 0) & (result <= 1)).all():
        raise PipelineError(f"导出的 ONNX 输出形状/值域无效: {result.shape}/{result}")


def train_verifier(data_dir: Path, model_path: Path, verifier_path: Path,
                   feature_models: dict[str, str]) -> None:
    import openwakeword

    positives = sorted((data_dir / "positive").glob("*.wav"))
    negatives = sorted((data_dir / "negative").glob("*.wav"))
    if not positives or not negatives:
        raise PipelineError(f"数据不完整（positive {len(positives)}，negative {len(negatives)}）。")
    for path in positives + negatives:
        warning = validate_clip(path)
        if warning:
            print(f"⚠ {warning}", file=sys.stderr)
    verifier_path.parent.mkdir(parents=True, exist_ok=True)
    openwakeword.train_custom_verifier(
        positive_reference_clips=[str(path) for path in positives],
        negative_reference_clips=[str(path) for path in negatives],
        output_path=str(verifier_path),
        model_name=str(model_path),
        inference_framework="onnx",
        melspec_model_path=feature_models["melspec"],
        embedding_model_path=feature_models["embedding"],
    )


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def compute_metrics(positive_scores: dict[str, float], negative_scores: dict[str, float],
                    silence_score: float, threshold: float, min_margin: float) -> dict[str, object]:
    min_positive_max = min(positive_scores.values()) if positive_scores else 0.0
    max_negative_max = max(negative_scores.values()) if negative_scores else 0.0
    margin = min_positive_max - max_negative_max
    recall_ok = all(score >= threshold for score in positive_scores.values())
    false_positive_ok = all(score < threshold for score in negative_scores.values())
    margin_ok = margin >= min_margin
    silence_ok = silence_score < threshold
    return {
        "positive_max": positive_scores,
        "negative_max": negative_scores,
        "margin": round(margin, 4),
        "silence_score": round(silence_score, 4),
        "recall_ok": recall_ok,
        "false_positive_ok": false_positive_ok,
        "margin_ok": margin_ok,
        "silence_ok": silence_ok,
        "pass": recall_ok and false_positive_ok and margin_ok and silence_ok,
    }


def validate_model(model_path: Path, verifier_path: Path, data_dir: Path,
                   feature_models: dict[str, str], threshold: float, min_margin: float) -> dict[str, object]:
    import numpy as np
    import openwakeword
    import scipy.io.wavfile

    model_kwargs: dict[str, object] = {
        "wakeword_models": [str(model_path)],
        "inference_framework": "onnx",
        "melspec_model_path": feature_models["melspec"],
        "embedding_model_path": feature_models["embedding"],
    }
    if verifier_path.is_file():
        model_kwargs["custom_verifier_models"] = {model_path.stem: str(verifier_path)}
        model_kwargs["custom_verifier_threshold"] = 0.3
    model = openwakeword.Model(**model_kwargs)
    prediction_key = list(model.models)[0]

    positives = sorted((data_dir / "positive").glob("*.wav"))
    negatives = sorted((data_dir / "negative").glob("*.wav"))

    def clip_max(path: Path) -> float:
        _, data = scipy.io.wavfile.read(str(path))
        if data.ndim == 2:
            data = data[:, 0]
        step = FRAME_SAMPLES
        return float(max(
            model.predict(data[i : i + step])[prediction_key]
            for i in range(0, data.shape[0] - step, step)
        ))

    positive_scores = {path.name: clip_max(path) for path in positives}
    negative_scores = {path.name: clip_max(path) for path in negatives}
    zeros = np.zeros(FRAME_SAMPLES, dtype=np.float32)
    silence_score = 0.0
    for _ in range(20):
        silence_score = float(model.predict(zeros)[prediction_key])
    return compute_metrics(positive_scores, negative_scores, silence_score, threshold, min_margin)


# ---------------------------------------------------------------------------
# Arguments and main loop
# ---------------------------------------------------------------------------

def parse_arguments(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="wakeword_pipeline.py",
        description="唤醒词自定义模型：数据收集 → 训练 → 验证 → 补录循环。",
    )
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR), help=f"录制数据目录（默认 {DEFAULT_DATA_DIR}）。")
    parser.add_argument("--wake-phrase", help="可选：唤醒词口令文本，录制时提示用户说出。")
    parser.add_argument("--positives", type=int, default=3, help="每轮录制的 positive 段数（默认 3）。")
    parser.add_argument("--negatives", type=int, default=2, help="每轮录制的 negative 段数（默认 2）。")
    parser.add_argument("--epochs", type=int, default=200, help="基础模型训练轮数（默认 200）。")
    parser.add_argument("--max-rounds", type=int, default=5, help="最大训练/补录轮数（默认 5）。")
    parser.add_argument("--threshold", type=float, default=0.5, help="唤醒判定阈值（默认 0.5）。")
    parser.add_argument("--min-margin", type=float, default=0.1, help="最小边界（默认 0.1）。")
    parser.add_argument("--device", default=":0", help="录音设备（默认 \":0\"）。")
    parser.add_argument("--no-augment", action="store_true", help="不附加合成静音/噪声负样本。")
    parser.add_argument("--force-record", action="store_true", help="首轮强制重新录制（覆盖已有片段）。")
    parser.add_argument("--play", action="store_true", help="每段录完后回放。")
    parser.add_argument("--yes", action="store_true", help="未达标时自动补录继续，不询问。")
    arguments = parser.parse_args(argv)
    if arguments.positives < 1 or arguments.negatives < 1:
        parser.error("--positives / --negatives 必须 >= 1")
    if arguments.max_rounds < 1:
        parser.error("--max-rounds 必须 >= 1")
    return arguments


def main(argv: list[str] | None = None) -> int:
    arguments = parse_arguments(argv if argv is not None else sys.argv[1:])
    data_dir = Path(arguments.data_dir)
    wake_models_dir = DEFAULT_WAKE_MODELS_DIR
    staging_dir = DEFAULT_STAGING_DIR
    wake_models_dir.mkdir(parents=True, exist_ok=True)
    model_path = wake_models_dir / "wakeword_model.onnx"
    verifier_path = wake_models_dir / "verifier.pkl"

    print("== 唤醒词全流程管线 ==")
    feature_models = feature_models_from_dir(wake_models_dir)

    existing_positives = list((data_dir / "positive").glob("*.wav")) if (data_dir / "positive").is_dir() else []
    existing_negatives = list((data_dir / "negative").glob("*.wav")) if (data_dir / "negative").is_dir() else []
    if not existing_positives or not existing_negatives or arguments.force_record:
        print("\n[第 0 步] 首次录制（之后轮次将用追加模式补录）")
        record_round(data_dir, arguments.device, arguments.positives, arguments.negatives,
                     append=False, wake_phrase=arguments.wake_phrase, play=arguments.play)

    for round_index in range(1, arguments.max_rounds + 1):
        positives = sorted((data_dir / "positive").glob("*.wav"))
        negatives = sorted((data_dir / "negative").glob("*.wav"))
        print(f"\n===== 第 {round_index} 轮（positive {len(positives)} 段 / negative {len(negatives)} 段）=====")

        print("[1/3] 训练基础模型 …")
        train_base_model(data_dir, staging_dir, feature_models, model_path,
                         epochs=arguments.epochs, augment=not arguments.no_augment, seed=42)
        validate_onnx(model_path)
        print(f"  基础模型: {model_path}（{model_path.stat().st_size} 字节）")

        print("[2/3] 训练 verifier …")
        train_verifier(data_dir, model_path, verifier_path, feature_models)
        print(f"  verifier: {verifier_path}（{verifier_path.stat().st_size} 字节）")

        print("[3/3] 验证 …")
        metrics = validate_model(model_path, verifier_path, data_dir, feature_models,
                                 arguments.threshold, arguments.min_margin)

        if metrics.get("pass"):
            print("\n🎉 验证达标！")
            print(f"  positive max: {metrics['positive_max']}")
            print(f"  negative max: {metrics['negative_max']}")
            print(f"  边界 {metrics['margin']:.3f}，静音 {metrics['silence_score']:.3f}")
            print("\n模型已写入专用目录：")
            print(f"  {model_path}")
            print(f"  {verifier_path}")
            print("接入：运行 python3 scripts/voice_assistant.py，说出你的唤醒词即可唤醒。")
            return 0

        print("\n验证未达标 ✗")
        for name, score in sorted(metrics["positive_max"].items()):
            mark = "✓" if score >= arguments.threshold else "✗ 未检出"
            print(f"  positive {name}: max={score:.3f} {mark}")
        for name, score in sorted(metrics["negative_max"].items()):
            mark = "✓" if score < arguments.threshold else "✗ 误激活"
            print(f"  negative {name}: max={score:.3f} {mark}")
        print(f"  边界 margin={metrics['margin']:.3f}（要求 ≥ {arguments.min_margin}）"
              f"{'✓' if metrics['margin_ok'] else '✗'}")
        print(f"  静音分数={metrics['silence_score']:.3f}（要求 < {arguments.threshold}）"
              f"{'✓' if metrics['silence_ok'] else '✗'}")

        if round_index >= arguments.max_rounds:
            print(f"\n已达最大轮数 {arguments.max_rounds}。请补录数据后重跑（推荐：增加 negative "
                  "覆盖部署环境自然说话与误激活样例，再补 1-2 段 positive 覆盖不同口音/音量）。")
            return 1

        if arguments.yes:
            decision = "y"
        else:
            try:
                decision = input("\n是否补录并继续训练？[y/N]: ").strip().lower()
            except EOFError:
                decision = "n"
        if decision not in ("y", "yes"):
            print("已中止。可手动补录后重跑：\n"
                  f"  python3 scripts/wakeword_pipeline.py --data-dir {data_dir}")
            return 1
        print("补录中（追加模式）…")
        record_round(data_dir, arguments.device, arguments.positives, arguments.negatives,
                     append=True, wake_phrase=arguments.wake_phrase, play=arguments.play)

    return 1


if __name__ == "__main__":
    try:
        ensure_training_context(sys.argv[1:])
        sys.exit(main())
    except PipelineError as error:
        print(f"错误: {error}", file=sys.stderr)
        sys.exit(2)
