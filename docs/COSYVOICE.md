# CosyVoice3 GGUF 中文 TTS（benchmark_cosyvoice_gguf.py）

> 平台说明：当前仅在 macOS（Apple Silicon）上测试通过；TTS 走 CrispASR Metal 加速，Linux / Windows 未测试。

TTS 使用社区 GGUF 转换（[`cstr/cosyvoice3-0.5b-2512-GGUF`](https://huggingface.co/cstr/cosyvoice3-0.5b-2512-GGUF)）与 [CrispASR](https://github.com/CrispStrobe/CrispASR) 预编译二进制（llama.cpp 系，macOS 走 Metal/GPU）。模型放在专用目录 **`.cache/models/tts/`**，**由用户手动放置**，不做版本锁定：

```
.cache/models/tts/
  bin/crispasr-macos/crispasr         # CrispASR 二进制（GitHub releases 手动下载）
  cstr-cosyvoice3-0.5b-2512-GGUF/*    # CosyVoice3 GGUF（llm/flow/hift/s3tok/campplus/voices）
  voices/                             # 音色 profile（active.json + profiles/<id>/{prompt.wav,prompt.txt}）
```

`voice_assistant.py` 启动 crispasr server（模型预加载在初始化完成），逐请求调用 `POST /v1/audio/speech`；输出 24 kHz mono WAV。模型替换后重启主程序即生效；缺文件时启动 fail closed 并提示缺什么。

## 音色（voice profile）与克隆流程（clone_tts_voice.py）

克隆音色即向专用目录添加一个受管 profile（`.cache/models/tts/voices/profiles/<id>/` 下的 `prompt.wav` + `prompt.txt` + `profile.json`），并让 `voices/active.json` 指向它。参考音频要求 3–30 秒、≥16 kHz、内容清晰；逐字稿与音频逐字一致。合成请求只使用当前活动 profile，不披露其他 profile 信息。

`scripts/clone_tts_voice.py` 一键完成克隆与激活（纯 Python 标准库；音频探测/转码优先使用系统 ffmpeg/ffprobe，已有合规 WAV 时不需要）：

```bash
# 1. 从 HuggingFace 语料克隆并激活（默认数据源 MatrixStudio/TTS-SCDuFSC）
python3 scripts/clone_tts_voice.py --consent
#    可选：--speaker <id> 按说话人过滤；--voice-id <id> 指定 profile ID；
#          --dataset <id> / --config / --split 切换语料；
#          --min-duration / --max-duration 调整参考时长要求
# 2. 本地参考 WAV + 逐字稿（逐字稿从 stdin 读取，不进入命令行参数）
python3 scripts/clone_tts_voice.py --reference-wav /abs/prompt.wav --prompt-text - --voice-id my-voice --consent < prompt.txt
# 3. 其他
python3 scripts/clone_tts_voice.py --list                        # 列出已有 profile
python3 scripts/clone_tts_voice.py --delete --voice-id <id> --consent   # 删除一个 profile
```

语料模式通过 datasets-server HTTP API 按行分页拉取，自动识别音频列/逐字稿列/说话人列，逐条下载候选音频并接受第一条满足时长 3–30 秒、采样率 ≥ 16 kHz、含逐字稿的行，转码为 16 kHz 单声道 PCM 后注册为 profile（只下载少量候选行，不下载整个语料）。添加/替换后重启 `python3 scripts/voice_assistant.py` 生效。

## 延迟基准（benchmark_cosyvoice_gguf.py）

`scripts/benchmark_cosyvoice_gguf.py` 测量模型预加载（初始化）耗时与逐轮 RTF（合成耗时 ÷ 音频时长，≤ 1 表示快于实时）：

```bash
python3 scripts/benchmark_cosyvoice_gguf.py --rounds 5
# RL 说话人版：--llm cosyvoice3-llm-rl-q4_k.gguf --backend cosyvoice3-tts-rl
```

本机（Apple M4 Pro，Metal）实测：

| 组合 | 模型预加载 | 中位延迟 | RTF | 快于实时 |
| --- | --- | --- | --- | --- |
| `llm-q4_k + flow-q8_0`（745 MB，默认） | 9.1s | 1.32s | 0.34 | 2.9× |
| `llm-rl-q4_k + flow-q8_0`（RL 说话人） | 9.1s | 1.18s | 0.35 | 2.8× |
| `llm-f16 + flow-f16`（全量参考） | 10.2s | 1.26s | 0.41 | 2.4× |
| my-voice 克隆音色（`llm-q4_k + flow-q8_0`） | 9.1s | 1.10s | 0.37 | 2.7× |

中位 RTF 超过 `--rtf-threshold`（默认 1.0）时退出码 1；`voice_assistant.py` 每次回复也会打印 `TTS 合成 …s（音频 …s, RTF …）`。调整模型/音色后复跑对比；目标中位 RTF ≤ 1.0，追求跟手体验 ≤ 0.5。

同仓库内可切换的量化变体：`llm-q4_k`（384 MB）/ `llm-rl-q4_k`（RL 说话人）/ `llm-f16`，`flow-q8_0` / `flow-f16` —— 换 `-m`/`--codec-model` 指向即可。

## 隐私边界

- TTS server 只监听 `127.0.0.1` 回环端口，不监听局域网；逐字稿只在启动时传入 crispasr 子进程参数，不打印、不写日志。
- 对话、转写与模型设置不由本项目持久化；`DEEPSEEK_API_KEY` 只从 `.env` 读取。
- 克隆脚本的语料模式只下载被选中的少量候选行音频（经 datasets-server），不下载整个语料；本地模式的逐字稿从 stdin 读取，不进入命令行参数与 shell 历史。
- 环境变量：`AI_CHAT_TTS_DIR` / `AI_CHAT_TTS_VOICES_DIR` 覆盖 TTS 模型 / 音色目录（`voice_assistant.py` 与 `clone_tts_voice.py` 同时生效）。
