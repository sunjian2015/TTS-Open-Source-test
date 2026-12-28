# TTS 开源测试

对多个开源 TTS（语音合成）系统进行推理性能基准测试，统一使用同一段文本，测量生成时长、推理耗时和 GPU 显存占用。

## 测试对象

| 脚本 | 模型 | 说明 |
|------|------|------|
| `cosyvoice3_test.py` | CosyVoice 3 (0.5B / 300M-SFT) | 支持零样本克隆、跨语言、指令控制、SFT 四种推理模式 |
| `kokoro_test.py` | Kokoro-82M-v1.1-zh | 基于 Misaki 前端 + G2PW 处理中文多音字 |
| `piper_test.py` | Piper (ONNX, medium) | 基于 ONNX Runtime 的轻量推理，GPU 加速 G2PW 音素化 |
| `qwen3_tts_test.py` | Qwen3-TTS (0.6B / 1.7B) | 支持 CustomVoice、VoiceDesign、VoiceClone 三种生成模式 |

## 测试方法

- **测试文本**：统一使用同一段汽车广告文案（约 80 字），保证跨模型可比性
- **迭代次数**：默认重复 10 次取平均
- **测量指标**：
  - 平均音频时长（秒）
  - 平均推理耗时（秒）
  - GPU 峰值显存占用（peak allocated / peak reserved，GiB）
- **设备**：CUDA GPU（Qwen3-TTS 使用 `cuda:1`，其余使用 `cuda:0`）

## 依赖

各脚本依赖对应项目的 Python 包，安装方式参考各自官方仓库：

- [CosyVoice](https://github.com/FunAudioLLM/CosyVoice)
- [Kokoro](https://github.com/thewh1teagle/kokoro-onnx) + [g2pw](https://github.com/HaujetZhao/G2PW) + [misaki](https://github.com/parakeet-team/misaki)
- [Piper](https://github.com/rhasspy/piper) + `onnxruntime-gpu`
- [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) + `flash-attn`

## 使用

每个脚本直接运行即可，输出结果打印到终端，生成的 wav 文件保存在脚本所在目录：

```bash
python cosyvoice3_test.py
python kokoro_test.py
python piper_test.py
python qwen3_tts_test.py
```

> **注意**：脚本中模型路径硬编码在 `/data/sunjian18534/models/` 下，使用前需修改为实际模型目录。

## 输出文件

- 终端打印：`平均时长`、`平均耗时`、`peak allocated`、`peak reserved`
- 磁盘文件：
  - CosyVoice：`zero_shot_{i}_{j}.wav`、`cross_lingual_{i}_{j}.wav`、`instruct_{i}_{j}.wav`、`300m_sft_{spk}_{j}.wav`
  - Kokoro：`{voice}.wav`
  - Piper：`{speaker}.wav`
  - Qwen3-TTS：`output.wav`

## 模型路径汇总

| 模型 | 默认路径 |
|------|----------|
| CosyVoice3-0.5B | `/data/sunjian18534/models/CosyVoice3-0.5B-2512` |
| CosyVoice-300M-SFT | `/data/sunjian18534/models/CosyVoice-300M-SFT` |
| Kokoro-82M-zh | `/data/sunjian18534/models/Kokoro-82M-v1.1-zh` |
| Piper 中文 | `/data/sunjian18534/models/piper/zh/{speaker}/zh_CN-{speaker}-medium.onnx` |
| G2PW | `/data/sunjian18534/models/g2pw/G2PWModel` |
| Qwen3-TTS | `/data/sunjian18534/models/Qwen3-TTS/{model_id}` |
