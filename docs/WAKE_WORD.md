# 自定义唤醒词（wakeword_pipeline.py）

> 平台说明：当前仅在 macOS（Apple Silicon）上测试通过；录制依赖 macOS avfoundation 采集，Linux / Windows 未测试。

唤醒词模型放在专用目录 **`.cache/models/wakeword/`**，**由用户手动放置/替换**，脚本不做版本锁定与下载：

```
.cache/models/wakeword/
  wakeword_model.onnx        # 唤醒词基础模型（.onnx 或 .tflite）
  melspectrogram.onnx        # 特征模型（与唤醒词模型同扩展名）
  embedding_model.onnx
  silero_vad.onnx            # Silero VAD
  verifier.pkl               # 可选：二次过滤 verifier
```

## 全流程（收集 → 训练 → 验证 → 补录循环）

`scripts/wakeword_pipeline.py` 是唯一入口，自包含数据收集/训练/验证：

```bash
# 用系统 python 运行即可；缺训练依赖时自动创建训练环境并重执行
python3 scripts/wakeword_pipeline.py --wake-phrase "小澜"
```

流程：

1. **数据收集**：目录为空或 `--force-record` 时用 ffmpeg 录制。positive 段提示"请说出唤醒词：<口令>"；negative 段显示要朗读的文本（不含唤醒词，8 段循环）或录环境声。默认 3 positive（3s）+ 2 negative（8s），可用 `--positives`/`--negatives`/`--device`/`--play` 调整。
2. **训练基础模型**：用 sidecar 同一套 `AudioFeatures`（特征模型取自专用目录）按 1280 samples 窗口提取 16×96 特征，训练与 `openwakeword.train.Model` 相同架构的 DNN，导出单文件 `wakeword_model.onnx`；默认附加 4 段合成负样本（静音/噪声/嗡声/沙沙声，解决纯静音误触发）。
3. **训练 verifier**：`openwakeword.train_custom_verifier`（logistic 回归），输出 `verifier.pkl`。
4. **验证**（`--threshold` 默认 0.5、`--min-margin` 默认 0.1）：所有 positive 检出 / 所有 negative 无误激活 / 边界达标 / 静音不触发，四项全过才达标。
5. **未达标** → 打印逐片段诊断，询问是否补录（追加编号）并继续训练，直到达标、用户拒绝或达到 `--max-rounds`（默认 5）；`--yes` 自动补录。

达标后模型就在专用目录里，直接运行 `python3 scripts/voice_assistant.py`，说出你的唤醒词即可唤醒。训练环境（`.cache/wakeword-training/venv`，torch/onnx/openwakeword 等，不锁版本）由管线自动准备。

## 更换模型

直接替换专用目录里的文件（文件名保持上述约定），重启主程序即生效。sidecar 按唤醒模型扩展名推断框架（`.onnx` → onnx / `.tflite` → tflite），预测 key 取文件名 stem（verifier 的 key 与之一致）。

## 隐私边界

- 唤醒前 PCM 只在本机内存进入 sidecar，不落盘、不写日志、不外发；唤醒命中前绝不进入 Whisper/LLM。
- 录制数据（`.cache/wakeword-data/`）为敏感语音，不提交到 Git；逐字稿/朗读文本不写入日志。
- 未放置唤醒词模型时主程序仍可启动（直接进入持续聆听），语音入口保持 fail-closed；`AI_CHAT_WAKEWORD_OFF=1` 可显式关闭唤醒门控（诊断选项）。
- 环境变量：`AI_CHAT_WAKEWORD_MODELS_DIR`（模型目录）、`AI_CHAT_WAKEWORD_PYTHON`（sidecar 运行环境 Python，默认 `.cache/wakeword-runtime/venv/bin/python`，由 app 自动准备）。
