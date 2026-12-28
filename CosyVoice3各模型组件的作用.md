# 调用流程
```text
文本 ──→ LLM（llm.pt）──→ 离散语音 token
                              ↓
参考音频 ──→ 提示 token／音色条件 ──→ Flow（flow.pt）
                                    ↓
                                   Mel
                                    ↓
                                  HiFT（hift.pt）
                                    ↓
                                   波形 
```
# 各文件的作用
| 文件／目录 | 在 CosyVoice 3 中的作用 |
|---|---|
| `cosyvoice3.yaml` | 组装说明书：定义 LLM、Flow、HiFT 的类与参数，以及采样率、token 帧率等。它不是模型权重。 |
| `llm.pt` | 文本／条件 → 语音 token 的 LLM 权重；普通 TTS 默认加载这一份。 |
| `llm.rl.pt` | 经 RL 后训练的另一份 LLM 权重。默认不加载；如需使用，要显式更改加载路径。 |
| `flow.pt` | 语音 token／参考条件 → Mel 频谱的 Flow Matching 模型权重。 |
| `hift.pt` | Mel → 最终波形的 HiFT 声码器权重。 |
| `speech_tokenizer_v3.onnx` | 从参考音频提取提示语音 token；不是生成语音的解码器。`speech_tokenizer_v3.batch.onnx` 是批量版本。 |
| `campplus.onnx` | 从参考音频提取说话人 embedding／音色条件。 |
| `CosyVoice-BlankEN/` | 构造 Qwen2 编码器和文本 tokenizer 所需的目录；不能仅因已有 `llm.pt` 就直接删除。 |
| `flow.decoder.estimator.fp32.onnx` | Flow 解码器的可选 ONNX 文件，用于 TensorRT 加速／转换；普通 PyTorch 推理不必启用。 |
| `config.json`、`configuration.json`、`README.md`、`asset/` | 仓库元数据、说明和示例资源；不是独立的生成模型。 |
