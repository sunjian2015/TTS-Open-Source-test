from pathlib import Path
from piper_tts import PiperVoice, PhonemeType
import numpy as np
import soundfile as sf
import onnxruntime as ort
import torch
import wave
import time

model_path_template = '/data/sunjian18534/models/piper/zh/{speaker}/zh_CN-{speaker}-medium.onnx'
g2pw_dir = '/data/sunjian18534/models/piper'
# speaker = 'chaowen'

def infer_tts(text, speakers, repeat):
    for voice in speakers:
        model_path = model_path_template.format(speaker=voice)
        model = PiperVoice.load(
            model_path,
            use_cuda=True,
            download_dir=Path(g2pw_dir)
        )

        if model.config.phoneme_type == PhonemeType.PINYIN:
            # # 初始化中文注音器（它通常到首次处理文本时才创建）
            print(model.phonemize("你好，这是测试。"))
            
            g2p_session = model._chinese_phonemizer.g2p.session_g2pw
            
            # print("环境可用:", ort.get_available_providers())
            # print("音色模型:", model.session.get_providers())
            # print("g2pW模型:", g2p_session.get_providers())
    
            if "CUDAExecutionProvider" not in g2p_session.get_providers():
                g2p_session.set_providers([
                    "CUDAExecutionProvider",
                    "CPUExecutionProvider",  # CUDA 不支持的算子允许回退
                ])
            print("g2pW模型:", g2p_session.get_providers())
        else:
            print(f"{voice} 不使用 g2pW，跳过其 GPU 设置")

        warmup_text = "你好，这是用于测试推理耗时的一句话。"
        list(model.synthesize(warmup_text))  # 预热；也会初始化中文音素化器
        
        total_time = 0
        total_duration = 0

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        for i in range(repeat):
            print('*' * 30, voice)
    
            t = time.perf_counter()
            chunks = list(model.synthesize(text))
            if not chunks:
                raise RuntimeError("没有生成音频")
            
            # audio = np.concatenate([chunk.audio_float_array for chunk in chunks])
            SR = chunks[0].sample_rate

            torch.cuda.synchronize()
            delta_t = time.perf_counter() - t
            # duration = 0
            wav = np.concatenate([chunk.audio_float_array for chunk in chunks])
            
            total_time += delta_t
            total_duration += len(wav) / SR
    
        print(f'平均时长: {total_duration / repeat}, 平均耗时: {total_time / repeat}')
        peak_alloc = torch.cuda.max_memory_allocated(torch.device("cuda:0")) / 1024**3   # 张量实际占用峰值
        peak_resv  = torch.cuda.max_memory_reserved(torch.device("cuda:0"))  / 1024**3   # 显存池预留峰值
        print(f"peak allocated: {peak_alloc:.2f} GiB")
        print(f"peak reserved : {peak_resv:.2f} GiB")
    
        # sf.write(f'{voice.split("/")[-1].split(".")[0]}.wav', wav, SR)
        sf.write(f'{voice}.wav', wav, SR)

        del model

if __name__ == '__main__':
    
    text = '理想L6，为家庭而生的中大型SUV。车长4925毫米，轴距2920毫米，后排腿部空间超两拳。满油满电续航1390公里，城市用电、长途用油。24.98万起，把家装进车里。'
    
    # # 直接传本地 .onnx 路径，会自动找同目录的 .onnx.json
    # model_path = model_path_template.format(speaker=speaker)
    # model = PiperVoice.load(
    #     model_path,
    #     use_cuda=True,
    #     download_dir=Path(g2pw_dir)
    # )
    
    speakers = ['chaowen', 'huayan', 'xiao_ya']

    infer_tts(text, speakers, 10)
    
    # with wave.open("output.wav", "wb") as wav_file:
    #     model.synthesize_wav("你好，这是本地模型测试。", wav_file)
