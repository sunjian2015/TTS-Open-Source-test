import time
import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel

# import logging
# import traceback

# class FlashAttentionWarningTrace(logging.Filter):
#     def filter(self, record):
#         if "Flash Attention 2 without specifying a torch dtype" in record.getMessage():
#             traceback.print_stack(limit=20)
#         return True

# logging.getLogger("transformers.modeling_utils").addFilter(
#     FlashAttentionWarningTrace()
# )

def load_text(txt_path):
    lis = []
    with open(txt_path) as fin:
        for line in fin:
            lis.append(line.strip())
    return ''.join(lis)

if __name__ == '__main__':
    models_root = '/data/sunjian18534/models/Qwen3-TTS'
    model_id = '12Hz-0.6B-CustomVoice'
    model_id = '12Hz-1.7B-CustomVoice'
    model_id = '12Hz-1.7B-VoiceDesign'
    model_id = '12Hz-0.6B-Base'
    model_id = '12Hz-1.7B-Base'

    instruct1 = '一位28岁左右的中国女性播音员，音色清亮温暖、圆润通透，吐字清晰标准，普通话标准无口音。情绪亲切自然、真诚有感染力，语速中等，语调起伏自然，重音落在关键词上，句尾略带上扬。近场电容麦克风录制，安静录音棚环境，无背景音乐、无混响、无杂音、无回声。'
    instruct2 = '一位32岁左右的中国男性播音员，音色低沉醇厚、胸腔共鸣充足，吐字清晰标准，普通话标准无口音。情绪沉稳自信、自然亲和，带适度的讲述感和对象感，语速中等（约每秒4字），节奏顿挫分明，重音落在关键词上，句尾收得干净不拖音。近场电容麦克风录制，安静录音棚环境，无背景音乐、无混响、无杂音、无回声。'
    
    model = Qwen3TTSModel.from_pretrained(
        f"{models_root}/{model_id}",
        device_map="cuda:1",
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )

    # text = load_text('input.txt')
    text = '理想L6，为家庭而生的中大型SUV。车长4925毫米，轴距2920毫米，后排腿部空间超两拳。满油满电续航1390公里，城市用电、长途用油。24.98万起，把家装进车里。'
    print(len(text)) # 164
    
    # extra_kwargs = {
    #     'temperature': 0.2,
    #     'top_p': 1.0,
    #     'top_k': 10,
    #     'repetition_penalty': 1.5
    # }

    # 普通TTS
    total_time = 0
    total_duration = 0
    repeat = 10
    # for speaker in ['Vivian', 'Serena', 'Uncle_Fu']:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()   # 训练前清零
    for _ in range(repeat):
        t = time.perf_counter()

        # # custom 生成
        # wavs, sr = model.generate_custom_voice(
        #     text=text,
        #     language="Chinese", # Pass `Auto` (or omit) for auto language adaptive; if the target language is known, set it explicitly.
        #     speaker=speaker, # Vivian, Serena, Uncle_Fu
        #     instruct="特别悲伤的语气", # 0.6B模型不起作用
        #     # **extra_kwargs,
        # )

        # # 指令生成
        # wavs, sr = model.generate_voice_design(
        #     text=text,
        #     language="Chinese", # Pass `Auto` (or omit) for auto language adaptive; if the target language is known, set it explicitly.
        #     instruct=instruct2, # 0.6B模型不起作用
        #     # **extra_kwargs,
        # )

        # 参考生成
        ref_audio = 'ref_nv.wav'
        ref_text = '这车口碑不错，车源正规，入手省心，日常通勤或者全家出游都够用。'
        # ref_audio = 'ref_nan.wav'
        # ref_text = '进口品质加上轿跑定位，颜值和操控都在线，这个价位能拿下很划算。'
        wavs, sr = model.generate_voice_clone(
            text=text,
            language="Chinese",
            ref_audio=ref_audio,
            ref_text=ref_text,
            # x_vector_only_mode=True,
        )


        delta_t = time.perf_counter() - t
        duration = len(wavs[0]) / sr
        total_time += delta_t
        total_duration += duration
        # print(f'生成时长: {duration:.2f}, 耗时: {delta_t}')
        # print('*' * 50)
    print(f'平均时长: {total_duration / repeat}, 平均耗时: {total_time / repeat}')
    t = time.perf_counter()
    sf.write(f"output.wav", wavs[0], sr)
    print(f'保存耗时: {time.perf_counter() - t}')
    
    peak_alloc = torch.cuda.max_memory_allocated(torch.device("cuda:1")) / 1024**3   # 张量实际占用峰值
    peak_resv  = torch.cuda.max_memory_reserved(torch.device("cuda:1"))  / 1024**3   # 显存池预留峰值
    print(f"peak allocated: {peak_alloc:.2f} GiB")
    print(f"peak reserved : {peak_resv:.2f} GiB")
    print('*' * 50)


