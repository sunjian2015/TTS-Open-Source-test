# Initalize a pipeline
from kokoro import KPipeline, KModel
import soundfile as sf
import numpy as np
import torch
import os
import time

import re

from g2pw import G2PWConverter
from misaki.zh_frontend import ZHFrontend, ZH_MAP
from pypinyin.contrib.tone_convert import (
    to_tone, to_initials, to_finals_tone3,
)


class G2PWFrontend(ZHFrontend):
    def __init__(self, model_dir=None, model_source=None, use_cuda=False):
        super().__init__()
        self.converter = G2PWConverter(
            style="pinyin",
            enable_non_tradional_chinese=True,  # g2pw 原参数就是这个拼写
            model_dir=model_dir,
            model_source=model_source,
            use_cuda=use_cuda,
        )

    def __call__(self, text, with_erhua=True):
        self._text = text
        self._pys = self.converter(text)[0]  # 按整个中文片段预测
        self._offset = 0
        try:
            return super().__call__(text, with_erhua=with_erhua)
        finally:
            self._text = None
            self._pys = None

    def _get_initials_finals(self, word):
        original = super()._get_initials_finals(word)

        start = self._text.find(word, self._offset)
        if start < 0:
            return original
        self._offset = start + len(word)

        pys = self._pys[start:self._offset]
        if len(pys) != len(word) or any(py is None for py in pys):
            return original

        initials, finals = [], []
        for char, py in zip(word, pys):
            marked = to_tone(py)
            initial = to_initials(marked)
            final = to_finals_tone3(
                marked, neutral_tone_with_five=True
            )

            # 与 Misaki 原前端保持一致
            if char == "嗯":
                final = "n2"
            if re.match(r"i\d", final):
                if initial in ("z", "c", "s"):
                    final = "i" + final
                elif initial in ("zh", "ch", "sh", "r"):
                    final = "ii" + final

            if initial and initial not in ZH_MAP:
                return original
            if re.sub(r"[1-5]$", "", final) not in ZH_MAP:
                return original

            initials.append(initial)
            finals.append(final)

        return initials, finals

# 🇺🇸 'a' => American English, 🇬🇧 'b' => British English
# 🇪🇸 'e' => Spanish es
# 🇫🇷 'f' => French fr-fr
# 🇮🇳 'h' => Hindi hi
# 🇮🇹 'i' => Italian it
# 🇯🇵 'j' => Japanese: pip install misaki[ja]
# 🇧🇷 'p' => Brazilian Portuguese pt-br
# 🇨🇳 'z' => Mandarin Chinese: pip install misaki[zh]

model_dir = '/data/sunjian18534/models/Kokoro-82M-v1.1-zh'
model_path = f'{model_dir}/kokoro-v1_1-zh.pth'
config_path = f'{model_dir}/config.json'
voice_dir = f'{model_dir}/voices'
repo_id = 'hexgrad/Kokoro-82M-v1.1-zh'

def run(pipeline, voices, SR, repeat):
    for voice in voices:
        total_time = 0
        total_duration = 0

        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        voice_path = f'{voice_dir}/{voice}.pt'
        for i in range(repeat):
            print('*' * 30, voice)

            t = time.perf_counter()
            generator = pipeline(
                text,
                voice=voice_path, # <= change voice here
                split_pattern=r'\n+',
                speed=0.8,
            )
            results = list(generator)
            
            torch.cuda.synchronize()
            delta_t = time.perf_counter() - t
            # duration = 0
            wavs = []
            for r in results:
                # if i == 0:
                #     print(f'{i} - graphemes/text: {r.graphemes}')
                #     print(f'{i} - phonemes: {r.phonemes}')
                wav = r.output.audio
                wavs.append(wav)
                # duration += len(wav) / SR
            wav = np.concatenate(wavs)
            total_time += delta_t
            total_duration += len(wav) / SR
    
        print(f'平均时长: {total_duration / repeat}, 平均耗时: {total_time / repeat}')
        peak_alloc = torch.cuda.max_memory_allocated(torch.device("cuda:0")) / 1024**3   # 张量实际占用峰值
        peak_resv  = torch.cuda.max_memory_reserved(torch.device("cuda:0"))  / 1024**3   # 显存池预留峰值
        print(f"peak allocated: {peak_alloc:.2f} GiB")
        print(f"peak reserved : {peak_resv:.2f} GiB")
    
        # sf.write(f'{voice.split("/")[-1].split(".")[0]}.wav', wav, SR)
        sf.write(f'{voice}.wav', wav, SR)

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

def test_long_text(pipeline, text, voice, SR):
    # 长文本切分
    sentences = re.split(r'(?<=[。！？；!?;])|\n+', text)
    chunks = split_long_text(sentences)

    # 开始合成
    voice_path = f'{voice_dir}/{voice}.pt'

    t = time.perf_counter()
    wavs = []
    for chunk in chunks:
        print(chunk)
        # for i in range(len(chunk)):
        generator = pipeline(
            chunk,
            voice=voice_path, # <= change voice here
            split_pattern=r'\n+',
            speed=1,
        )
        result = next(generator)
        wav = result.output.audio.detach().cpu().numpy().reshape(-1)
        # if i == 0 and len(wavs) > 0:
        #     wav = np.concatenate([np.zeros(1200), wav]) #句子之间停顿约0.2秒
        wavs.append(wav)
    
    torch.cuda.synchronize()
    delta_t = time.perf_counter() - t
    print(f'use time: {delta_t}, total voices: {len(wavs)}')

    trim_len = int(SR * 0.5) # 裁掉 400 毫秒
    for i in range(len(wavs)):
        wavs[i] = wavs[i][:-trim_len]
    wav = np.concatenate(wavs)
    sf.write(f'kokoro_long_{voice}.wav', wav, SR)

if __name__=='__main__':
    text = '理想L6，为家庭而生的中大型SUV。车长4925毫米，轴距2920毫米，后排腿部空间超两拳。满油满电续航1390公里，城市用电、长途用油。24.98万起，把家装进车里。'
    # voices = os.listdir(voice_dir)
    voice = f'{voice_dir}/zf_001.pt'
    device = torch.device('cuda:0')
    # device = torch.device('cpu')

    # 处理英文音素
    en_pipeline = KPipeline(lang_code='a', repo_id=repo_id, model=False)
    def en_callable(text):
        if text == 'Kokoro':
            return 'kˈOkəɹO'
        elif text == 'Sol':
            return 'sˈOl'
        return next(en_pipeline(text)).phonemes

    model = KModel(config=config_path, model=model_path).to(device).eval()
    pipeline = KPipeline(lang_code='z', model=model, repo_id=repo_id, trf=True, en_callable=en_callable)
    SR = 24000

    # text = "这辆SUV采用L形布局。"
    # print(pipeline.g2p(text)[0])
    # print("L:", next(en_pipeline("L")).phonemes)
    # print("SUV:", next(en_pipeline("SUV")).phonemes)
    
    # repeat = 10
    voices = [
        'zf_001', 'zf_002', 'zf_003', 'zf_004', 'zf_005',
        'zm_009', 'zm_010', 'zm_011', 'zm_012', 'zm_013'
    ]

    # # 原始调用
    # run(pipeline, voices, SR, 10)

    # 使用 g2pw 处理多音字
    g2p_model_dir = '/data/sunjian18534/models/g2pw/G2PWModel'
    g2p_tokenizer_dir = '/data/sunjian18534/models/g2pw/bert-base-chinese'
    use_cuda = False if device.type == 'cpu' else True
    pipeline.g2p.frontend = G2PWFrontend(g2p_model_dir, g2p_tokenizer_dir, use_cuda)
    
    # run(pipeline, voices[:1], SR, 1)

    texts = []
    with open('twgx.txt') as fin:
        for line in fin:
            texts.append(line.strip())
    text = ''.join(texts)
    test_long_text(pipeline, text, 'zf_001', SR)


