# VoiceMate — 语音 AI 助手部署全流程整合

🌐 **中文** | [English](README.en.md)

本项目把「语音 AI 助手」从**部署到运行的完整流程**整合归纳进一个仓库：一条命令完成模型下载 → STT 安装 → 音色克隆 → 唤醒词训练，随后按「唤醒 → 识别 → 对话 → 合成 → 播放」循环运行。语音链路（唤醒词、ASR、TTS）全部本地运行，只有大模型对话走云端 API —— **目前仅支持 DeepSeek**。

全部代码（setup、运行时、验证）均为纯 Python 标准库，不依赖任何第三方 Python 包（麦克风采集使用系统 ffmpeg，播放使用 macOS `afplay`；TTS 使用 CrispASR 预编译二进制 + GGUF 模型，无 Python 依赖）。

> **⚠️ 平台说明：当前仅在 macOS 上测试通过**（Apple Silicon / M4 Pro，macOS 14+）。本项目依赖 macOS 系统组件（`afplay`、avfoundation 麦克风采集、CrispASR Metal 加速）与 Homebrew，Linux / Windows 未经测试，不保证可用。

## 工作流程

**运行时循环**（`voice_assistant.py`）：

```
语音助手运行循环（voice_assistant.py）
────────────────────────────────────────────────────────────
麦克风采集 ──▶ 语音唤醒 ──▶ 本地语音识别 ──▶ DeepSeek 对话 ──▶ 语音合成 ──▶ 扬声器播放
(ffmpeg)     openWakeWord   whisper-server  (云端 API)     CrispASR     (afplay)
16kHz PCM    唤醒词命中才进入 中文转写         生成文本回复      CosyVoice3   24kHz WAV
                                                              │
                                                              ▼
                                       回到聆听，等待下一次唤醒（循环）
────────────────────────────────────────────────────────────
```

**一键部署管线**（`setup_and_run.py`，每步幂等，已就绪即跳过）：

```
一键部署管线（setup_and_run.py）
────────────────────────────────────────────────────────────
① 模型下载 ──▶ ② STT 安装 ──▶ ③ 音色克隆 ──▶ ④ 唤醒词训练 ──▶ ⑤ 启动 app
CrispASR 二进制   whisper-server   MatrixStudio/    wakeword_      voice_
+ CosyVoice3     + whisper.cpp    TTS-SCDuFSC      pipeline.py    assistant.py
GGUF（GitHub/HF） 模型（HF）       语料（HF）        （录制→训练）
────────────────────────────────────────────────────────────
```

## 全流程一览

| 环节 | 方案 | 运行位置 | 说明 |
| --- | --- | --- | --- |
| 唤醒词训练 | `wakeword_pipeline.py`（录制 → 训练 → 验证 → 补录） | 本机 | 自定义唤醒口令 |
| 语音唤醒 | openWakeWord（sidecar） | 本机 | 唤醒前音频不离开本机内存 |
| 语音识别 ASR | whisper.cpp / whisper-server + ggml 模型 | 本机 | 中文转写 |
| 大模型对话 LLM | DeepSeek（deepseek-chat） | 云端 API | **目前仅支持 DeepSeek** |
| 语音合成 TTS | CrispASR + CosyVoice3 GGUF | 本机（Metal 加速） | 中文合成，克隆音色 |
| 音色克隆 | 默认语料 MatrixStudio/TTS-SCDuFSC | 本机 | 零样本音色 profile |

## 组成（仅 5 个脚本）

- `scripts/setup_and_run.py`：**总入口（一键准备 + 启动）**。自动依次完成 TTS 模型下载（CrispASR 二进制 + CosyVoice3 GGUF）、STT 安装（whisper-server + whisper.cpp 模型）、音色克隆（默认 MatrixStudio/TTS-SCDuFSC）、唤醒词模型训练，最后启动 app；每项幂等，全部就绪时直接运行 `voice_assistant.py`。`--check` 只报告就绪状态。
- `scripts/voice_assistant.py`：**app 主程序**。读取 `.env`，启动 whisper-server（STT）、crispasr TTS server（CosyVoice3 GGUF）、唤醒 sidecar（内置 `--sidecar` 子命令，模型从专用目录读取），按“唤醒 → 应答 → 聆听 → DeepSeek → 合成 → 播放”循环。
- `scripts/wakeword_pipeline.py`：**唤醒词自定义模型全流程**。数据收集（录制 positive/negative，含朗读提示）→ 训练基础模型 + verifier → 验证（检出/误激活/边界/静音）→ 未达标提示补录循环；训练环境与模型写入专用目录 `.cache/models/wakeword/`。
- `scripts/clone_tts_voice.py`：**音色克隆流程**。从 HuggingFace 语料（默认 [MatrixStudio/TTS-SCDuFSC](https://huggingface.co/datasets/MatrixStudio/TTS-SCDuFSC)，datasets-server HTTP API，无需第三方包）或本地参考 WAV 生成参考音频 + 逐字稿，注册并激活一个 CosyVoice 音色 profile（含校验、转码、删除/列表）。
- `scripts/benchmark_cosyvoice_gguf.py`：**CosyVoice GGUF 延迟基准**（RTF 口径，Metal 加速）。

## 环境要求

- 平台：**仅 macOS**（当前仅在 Apple Silicon / M4 Pro、macOS 14+ 上测试通过；依赖 macOS 自带 `afplay`、avfoundation 采集与 Metal 加速，Linux / Windows 未测试）。
- Python 3.10+（主程序；openWakeWord 打包要求系统级 CPython 3.12，见 docs/WAKE_WORD.md；TTS 为预编译二进制，无 Python 要求）。
- ffmpeg（麦克风采集，`brew install ffmpeg`）。
- 首次全自动安装还需 Homebrew（仅用于自动安装 whisper-server 的 `whisper-cpp` 公式；已有 whisper-server 二进制时不需要）。
- 聊天后端：DeepSeek API（需要平台 API Key）。

## 安装与配置（一行运行）

```bash
# 1. 创建 .env 并填入 DeepSeek API Key
cp .env.example .env
# 编辑 .env：DEEPSEEK_API_KEY=sk-...

# 2. 一键准备 + 启动：自动下载 TTS 模型 → 安装 STT → 克隆音色（默认语料）
#    → 训练唤醒词（录制你的唤醒词口令）→ 启动 app
python3 scripts/setup_and_run.py

# 其他常用用法
python3 scripts/setup_and_run.py --check          # 只检查各项就绪状态
python3 scripts/setup_and_run.py --no-run         # 只准备，不启动
python3 scripts/setup_and_run.py --wake-phrase 小澜 --force-wakeword   # 指定口令并强制重训
```

首次运行 ffmpeg 采集麦克风时，macOS 会弹出麦克风授权提示，请允许。说你的唤醒词唤醒助手，说完后等待回复语音播放。唤醒词训练是交互式的（录制/补录）；全部就绪后再跑一次 `python3 scripts/setup_and_run.py` 会直接启动 app。

## 模型目录（setup_and_run.py 自动下载，替换后重启即生效）

TTS 模型与唤醒词模型放在专用目录：`setup_and_run.py` 自动下载/校验缺失部分（CrispASR 二进制来自 GitHub releases，GGUF 与 whisper.cpp 模型来自 HuggingFace，均带大小校验），也可手动放置/替换，替换文件后重启即生效：

```
.cache/models/
  tts/                         # TTS（CosyVoice3 GGUF + CrispASR 二进制）
    bin/crispasr-macos/crispasr
    cstr-cosyvoice3-0.5b-2512-GGUF/{llm-q4_k,flow-q8_0,hift-f16,s3tok-f16,campplus-f16,voices}.gguf
    voices/                    # 音色 profile（active.json + profiles/<id>/{prompt.wav,prompt.txt,profile.json}）
  wakeword/                    # 唤醒词（wakeword_pipeline.py 训练产物或手动放置）
    wakeword_model.onnx        # 唤醒词基础模型（.onnx 或 .tflite）
    melspectrogram.onnx        # 特征模型（与唤醒词模型同扩展名）
    embedding_model.onnx
    silero_vad.onnx
    verifier.pkl               # 可选：二次过滤 verifier
```

模型文件齐全性由 app 启动时检查（fail closed，缺什么提示什么）；替换文件后重启即生效。

## TTS 实现与基准

语音合成使用社区 GGUF 转换（[`cstr/cosyvoice3-0.5b-2512-GGUF`](https://huggingface.co/cstr/cosyvoice3-0.5b-2512-GGUF)）与 [CrispASR](https://github.com/CrispStrobe/CrispASR) 预编译二进制（llama.cpp 系，macOS 走 Metal/GPU）。模型预加载在初始化（server 启动）完成，之后逐请求只付合成成本。本机（Apple M4 Pro）实测：

| 组合 | 模型预加载 | 中位延迟 | RTF | 快于实时 |
| --- | --- | --- | --- | --- |
| `llm-q4_k + flow-q8_0`（745 MB，默认） | 9.1s | 1.32s | 0.34 | 2.9× |
| `llm-rl-q4_k + flow-q8_0`（RL 说话人） | 9.1s | 1.18s | 0.35 | 2.8× |
| `llm-f16 + flow-f16`（全量参考） | 10.2s | 1.26s | 0.41 | 2.4× |
| my-voice 克隆音色（`llm-q4_k + flow-q8_0`） | 9.1s | 1.10s | 0.37 | 2.7× |

RTF = 合成耗时 ÷ 音频时长，≤ 1 表示快于实时。更换模型/音色后用 `scripts/benchmark_cosyvoice_gguf.py --rounds 5` 复测（中位 RTF 超阈值退出码 1）。详见 `docs/COSYVOICE.md` 的「延迟基准与模型选型」。

## 音色克隆

克隆音色即向专用目录添加一个受管 profile（`.cache/models/tts/voices/profiles/<id>/` 下的 `prompt.wav` + `prompt.txt` + `profile.json`，并让 `voices/active.json` 指向它）。参考音频要求 3–30 秒、≥16 kHz、内容清晰；逐字稿与音频逐字一致。

`scripts/clone_tts_voice.py` 一键完成克隆与激活：

```bash
# 从 HuggingFace 语料克隆并激活（默认数据源 MatrixStudio/TTS-SCDuFSC）
python3 scripts/clone_tts_voice.py --consent
# 或使用本地参考 WAV（逐字稿从 stdin 读取）
python3 scripts/clone_tts_voice.py --reference-wav /abs/prompt.wav --prompt-text - --voice-id my-voice --consent < prompt.txt

python3 scripts/clone_tts_voice.py --list                          # 列出已有 profile
python3 scripts/clone_tts_voice.py --delete --voice-id <id> --consent  # 删除一个 profile
```

语料模式通过 datasets-server HTTP API 按行分页拉取并只下载少量候选音频，自动选取满足时长/采样率/逐字稿要求的样本，转码为 16 kHz 单声道 PCM 后注册。添加后重启 `python3 scripts/voice_assistant.py` 生效；详见 `docs/COSYVOICE.md`。

> 注意：默认语料 [MatrixStudio/TTS-SCDuFSC](https://huggingface.co/datasets/MatrixStudio/TTS-SCDuFSC) 采用 **CC BY-NC-ND 4.0** 许可（非商业、禁止演绎），克隆音色请仅用于个人/非商业用途，并遵守语料卡片的使用条款。

## 致谢（相关项目）

本项目是这些优秀开源项目/服务之上的整合与编排，特别感谢以下作者与社区：

| 项目 | 在本项目中的角色 | 许可 | 链接 |
| --- | --- | --- | --- |
| openWakeWord | 语音唤醒引擎（sidecar，本地） | Apache-2.0 | https://github.com/dscripka/openWakeWord |
| whisper.cpp | 本地语音识别（whisper-server + ggml 模型） | MIT | https://github.com/ggml-org/whisper.cpp |
| DeepSeek | 大模型对话 API（本项目唯一 LLM 后端） | 平台服务 | https://platform.deepseek.com/ |
| CrispASR | TTS 推理引擎（预编译二进制，Metal 加速） | MIT | https://github.com/CrispStrobe/CrispASR |
| cstr/cosyvoice3-0.5b-2512-GGUF | CosyVoice3 的 GGUF 转换模型（中文/多语合成） | Apache-2.0 | https://huggingface.co/cstr/cosyvoice3-0.5b-2512-GGUF |
| FunAudioLLM/Fun-CosyVoice3-0.5B-2512 | CosyVoice3 上游原始模型 | Apache-2.0 | https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512 |
| MatrixStudio/TTS-SCDuFSC | 音色克隆默认语料 | CC BY-NC-ND 4.0 | https://huggingface.co/datasets/MatrixStudio/TTS-SCDuFSC |
| ffmpeg / afplay | 麦克风采集 / 音频播放（系统工具） | LGPL/GPL / 系统自带 | https://ffmpeg.org/ |

模型、二进制与语料的版权与许可以各自项目为准；本项目仅负责下载、校验与编排。

## 安全边界

- 唤醒前 PCM 只在本机内存中进入 openWakeWord sidecar，不落盘、不写日志、不外发；唤醒命中前绝不进入 Whisper/LLM。
- 对话、转写与模型设置不由本项目持久化。
- TTS server 只监听 `127.0.0.1` 回环端口（crispasr `--host 127.0.0.1`），不监听局域网。
- `DEEPSEEK_API_KEY` 只从 `.env` 读取（`.env` 已被 `.gitignore` 忽略），不进入任何日志。

## Buy me a coffee ☕

如果这个项目对你有帮助，欢迎请作者喝杯咖啡，支持持续维护：

[![Buy me a coffee](https://img.shields.io/badge/Buy%20me%20a%20coffee-Buy%20me%20a%20coffee-FF813F?style=flat-square&logo=buymeacoffee&logoColor=white)](https://couchette.github.io/donate/)


## License

本项目基于 [BSD 2-Clause "Simplified" License](LICENSE) 发布。
