import sys
sys.path.append('/data/sunjian18534/code/CosyVoice/third_party/Matcha-TTS')
sys.path.append('/data/sunjian18534/code/CosyVoice')
from cosyvoice.cli.cosyvoice import AutoModel
import torchaudio
import torch
import time
import re

def inference_zero_shot(model, text, ref_audios, ref_texts):
    repeat = 10
    
    for i in range(len(ref_audios)):
        print('*' * 30, ref_audios[i])
        total_time = 0
        total_duration = 0

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(repeat):
            t = time.perf_counter()
            results = model.inference_zero_shot(
                text, 
                f'You are a helpful assistant.<|endofprompt|>{ref_texts[i]}', 
                ref_audios[i], 
                stream=False,
                speed=1.0
            )
            results = list(results) # 生成器转成列表
            torch.cuda.synchronize()
            delta_t = time.perf_counter() - t
            duration = 0
            for r in results:
                duration += r['tts_speech'].shape[-1] / model.sample_rate
            total_time += delta_t
            total_duration += duration
        print(f'平均时长: {total_duration / repeat}, 平均耗时: {total_time / repeat}')
        peak_alloc = torch.cuda.max_memory_allocated(torch.device("cuda:0")) / 1024**3   # 张量实际占用峰值
        peak_resv  = torch.cuda.max_memory_reserved(torch.device("cuda:0"))  / 1024**3   # 显存池预留峰值
        print(f"peak allocated: {peak_alloc:.2f} GiB")
        print(f"peak reserved : {peak_resv:.2f} GiB")
        
        # for j, result in enumerate(results):
        #     torchaudio.save(f'zero_shot_{i}_{j}.wav', result['tts_speech'], cosyvoice.sample_rate)

        # 保存成一个音频
        parts = [r["tts_speech"].detach().cpu() for r in results]
        wav = torch.cat(parts, dim=-1)
        torchaudio.save("cosyvoice_long.wav", wav, cosyvoice.sample_rate)

def inference_cross_lingual(model, text, ref_audios, use_control=False):
    if use_control:
        text = '[laughter]' + text.replace('。', '。[laughter]')

    repeat = 10
    for i in range(len(ref_audios)):
        print('*' * 30, ref_audios[i])
        total_time = 0
        total_duration = 0

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(repeat):
            t = time.perf_counter()
            # 
            results = model.inference_cross_lingual(
                f'You are a helpful assistant.<|endofprompt|>{text}',
                ref_audios[i],
                stream=False,
                speed=1.0
            )
            
            results = list(results) # 生成器转成列表
            torch.cuda.synchronize()
            delta_t = time.perf_counter() - t
            duration = 0
            for r in results:
                duration += r['tts_speech'].shape[-1] / model.sample_rate
            total_time += delta_t
            total_duration += duration
        print(f'平均时长: {total_duration / repeat}, 平均耗时: {total_time / repeat}')
        peak_alloc = torch.cuda.max_memory_allocated(torch.device("cuda:0")) / 1024**3   # 张量实际占用峰值
        peak_resv  = torch.cuda.max_memory_reserved(torch.device("cuda:0"))  / 1024**3   # 显存池预留峰值
        print(f"peak allocated: {peak_alloc:.2f} GiB")
        print(f"peak reserved : {peak_resv:.2f} GiB")
        
        for j, result in enumerate(results):
            torchaudio.save(f'cross_lingual_{i}_{j}.wav', result['tts_speech'], cosyvoice.sample_rate)

def inference_instruct2(model, text, ref_audios, instruct):
    instruct = 'You are a helpful assistant. ' + instruct + '<|endofprompt|>'
    repeat = 10
    for i in range(len(ref_audios)):
        print('*' * 30, ref_audios[i])
        total_time = 0
        total_duration = 0

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(repeat):
            t = time.perf_counter()
            # 
            results = model.inference_instruct2(
                text,
                instruct,
                ref_audios[i],
                stream=False,
                speed=1.0
            )
            
            results = list(results) # 生成器转成列表
            torch.cuda.synchronize()
            delta_t = time.perf_counter() - t
            duration = 0
            for r in results:
                duration += r['tts_speech'].shape[-1] / model.sample_rate
            total_time += delta_t
            total_duration += duration
        print(f'平均时长: {total_duration / repeat}, 平均耗时: {total_time / repeat}')
        peak_alloc = torch.cuda.max_memory_allocated(torch.device("cuda:0")) / 1024**3   # 张量实际占用峰值
        peak_resv  = torch.cuda.max_memory_reserved(torch.device("cuda:0"))  / 1024**3   # 显存池预留峰值
        print(f"peak allocated: {peak_alloc:.2f} GiB")
        print(f"peak reserved : {peak_resv:.2f} GiB")
        
        for j, result in enumerate(results):
            torchaudio.save(f'instruct_{i}_{j}.wav', result['tts_speech'], cosyvoice.sample_rate)

def inference_300m_sft(model, text, spk='中文女'):
    # spks = model.list_available_spks()

    repeat = 10

    total_time = 0
    total_duration = 0

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(repeat):
        t = time.perf_counter()
        results = model.inference_sft(
            text,
            spk,
            stream=False,
            speed=1.0
        )
        
        results = list(results) # 生成器转成列表
        torch.cuda.synchronize()
        delta_t = time.perf_counter() - t
        duration = 0
        for r in results:
            duration += r['tts_speech'].shape[-1] / model.sample_rate
        total_time += delta_t
        total_duration += duration
    print(f'平均时长: {total_duration / repeat}, 平均耗时: {total_time / repeat}')
    peak_alloc = torch.cuda.max_memory_allocated(torch.device("cuda:0")) / 1024**3   # 张量实际占用峰值
    peak_resv  = torch.cuda.max_memory_reserved(torch.device("cuda:0"))  / 1024**3   # 显存池预留峰值
    print(f"peak allocated: {peak_alloc:.2f} GiB")
    print(f"peak reserved : {peak_resv:.2f} GiB")
    
    # for j, result in enumerate(results):
    #     torchaudio.save(f'300m_sft_{spk}_{j}.wav', result['tts_speech'], cosyvoice.sample_rate)

    # 保存成一个音频
    parts = [r["tts_speech"].detach().cpu() for r in results]
    wav = torch.cat(parts, dim=-1)
    torchaudio.save("cosyvoice_long.wav", wav, cosyvoice.sample_rate)

def split_long_text(sentences, max_length=100):
    chunks = []
    current = ''
    for s in sentences:
        if len(s) > max_length:
            if current:
                chunks.append(current)
                current = ""
            chunks.append(s)
        elif len(current) + len(s) <= max_length:
            current += s
        else:
            chunks.append(current)
            current = s
    if current:
        chunks.append(current)
    return chunks

def inference_long_text_zero_shot(model, text, ref_audio, ref_text):
    sentences = re.split(r'(?<=[。！？；!?;])|\n+', text)
    
    max_length = max(80, len(ref_text))
    chunks = split_long_text(sentences, max_length)
    
    t = time.perf_counter()
    results = []
    for chunk in chunks:
        # for ctext in chunk:
        # # 保证每次只产生一段语音
        # parts = model.frontend.text_normalize(
        #     chunk, split=True, text_frontend=True
        # )
        # normalized = "".join(parts)
        result = model.inference_zero_shot(
            chunk, 
            f'You are a helpful assistant.<|endofprompt|>{ref_text}', 
            ref_audio, 
            stream=False,
            speed=1.0,
            # text_frontend=False
        )
        results.append(next(result)) # 生成器转成列表
    torch.cuda.synchronize()
    delta_t = time.perf_counter() - t
    duration = 0
    for r in results:
        duration += r['tts_speech'].shape[-1] / model.sample_rate
    
    print(f'平均时长: {duration}, 平均耗时: {delta_t}')
    peak_alloc = torch.cuda.max_memory_allocated(torch.device("cuda:0")) / 1024**3   # 张量实际占用峰值
    peak_resv  = torch.cuda.max_memory_reserved(torch.device("cuda:0"))  / 1024**3   # 显存池预留峰值
    print(f"peak allocated: {peak_alloc:.2f} GiB")
    print(f"peak reserved : {peak_resv:.2f} GiB")
    
    # for j, result in enumerate(results):
    #     torchaudio.save(f'zero_shot_{i}_{j}.wav', result['tts_speech'], cosyvoice.sample_rate)

    # 保存成一个音频
    parts = [r["tts_speech"].detach().cpu() for r in results]
    wav = torch.cat(parts, dim=-1)
    torchaudio.save("cosyvoice_long.wav", wav, cosyvoice.sample_rate)

if __name__ == '__main__':
    text = '理想L6，为家庭而生的中大型SUV。车长4925毫米，轴距2920毫米，后排腿部空间超两拳。满油满电续航1390公里，城市用电、长途用油。24.98万起，把家装进车里。'
    # 参考生成
    ref_audios = ['ref_nv.wav', 'ref_nan.wav']
    ref_texts = [
        '这车口碑不错，车源正规，入手省心，日常通勤或者全家出游都够用。',
        '进口品质加上轿跑定位，颜值和操控都在线，这个价位能拿下很划算。'
    ]
    
    model_dir = '/data/sunjian18534/models/CosyVoice3-0.5B-2512'
    model_dir = '/data/sunjian18534/models/CosyVoice-300M-SFT'

    cosyvoice = AutoModel(model_dir=model_dir)

    # print("Qwen 权重:", next(cosyvoice.model.llm.llm.model.parameters()).dtype)
    # print("语音 embedding:", cosyvoice.model.llm.speech_embedding.weight.dtype)

    # # 仅当上面分别显示 bfloat16、float32 时，用于验证：
    # cosyvoice.model.llm.llm.model.float()
    
    # # zero_shot usage
    # inference_zero_shot(cosyvoice, text, ref_audios, ref_texts)
    texts = []
    with open('twgx.txt') as fin:
        for line in fin:
            texts.append(line.strip())
    text = ''.join(texts)
    inference_long_text_zero_shot(cosyvoice, text, ref_audios[0], ref_texts[0])
    
    # # cross lingual
    # inference_cross_lingual(cosyvoice, text, ref_audios, True)

    # # instruct
    # instruct = '请用广东话表达。'
    # instruct = '请用四川话表达。'
    # instruct = '请尽可能快速的说一句话。'
    # instruct = '请用悲伤的语气表达。'
    # inference_instruct2(cosyvoice, text, ref_audios, instruct)

    # # 300M-SFT
    # # model.list_available_spks() #['中文女', '中文男', '日语男', '粤语女', '英文女', '英文男', '韩语女']
    # inference_300m_sft(cosyvoice, text, '日语男')

    # # hotfix usage
    # for i, j in enumerate(cosyvoice.inference_zero_shot('高管也通过电话、短信、微信等方式对报道[j][ǐ]予好评。', 'You are a helpful assistant.<|endofprompt|>希望你以后能够做的比我还好呦。',
    #                                                     './asset/zero_shot_prompt.wav', stream=False)):
    #     torchaudio.save('hotfix_{}.wav'.format(i), j['tts_speech'], cosyvoice.sample_rate)


