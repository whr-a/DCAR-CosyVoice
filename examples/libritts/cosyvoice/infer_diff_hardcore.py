#!/usr/bin/env python3
# Copyright (c) 2024 Alibaba Inc (authors: Xiang Lyu)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# …
# 不再使用 argparse，一切参数都在这里定义

import os
import logging
import random
import numpy as np
import torch
import torchaudio
import time
from tqdm import tqdm
from hyperpyyaml import load_hyperpyyaml
from torch.utils.data import DataLoader
from cosyvoice.cli.model import CosyVoiceModel, CosyVoice2Model
from cosyvoice.dataset.dataset import Dataset

# —— 在这里硬编码所有参数 —— #
# 推理模式列表：['sft','zero_shot']
MODE_LIST = ['sft']

# 你要跑哪个数据集，下例以 test-clean 为例
DATASET = 'test-clean'

# 随机种子
SEED = 1

# 是否启用 KV cache
HAVE_KV_CACHE = True

# 下面这些路径都可以按需改成绝对路径或者相对路径
CONFIG      = 'conf/infer_nodiff_mtp.yaml'
PROMPT_DATA = f'data/{DATASET}/parquet/data.list'
PROMPT_UTT2 = f'data/{DATASET}/parquet/utt2data.list'
TTS_TEXT    = os.path.abspath('trans_long_wav.json')

# 你的模型文件
LLM_MODEL    = os.path.abspath('exp/cosyvoice_noDiff_mtp/llm/torch_ddp/llm_ep20.pt')
FLOW_MODEL   = os.path.expanduser('../../../pretrained_models/CosyVoice-300M/flow.pt')
HIFI_MODEL   = os.path.expanduser('../../../pretrained_models/CosyVoice-300M/hift.pt')

# 推理结果要输出到哪里
RESULT_ROOT = os.path.abspath(f'exp/cosyvoice_noDiff_ep20_seed{SEED}_testtest/{DATASET}')

# 采样率
SAMPLE_RATE = 22050  # 如果你的 config 里是别的，记得同步

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def load_model(config_path):
    """根据你的 config 自动选择 CosyVoiceModel 还是 CosyVoice2Model"""
    with open(config_path, 'r') as f:
        cfg = load_hyperpyyaml(f)
    # try:
    #     model = CosyVoice2Model(cfg['llm'], cfg['flow'], cfg['hift'])
    # except KeyError:
    model = CosyVoiceModel(cfg['llm'], cfg['flow'], cfg['hift'])
    return model, cfg

def infer_one_mode(model, cfg, mode: str):
    os.makedirs(RESULT_ROOT + '/' + mode, exist_ok=True)
    wav_scp = os.path.join(RESULT_ROOT, mode, 'wav.scp')
    rtf_txt = os.path.join(RESULT_ROOT, mode, 'rtf.txt')

    dataset = Dataset(
        PROMPT_DATA,
        data_pipeline=cfg['data_pipeline'],
        mode='inference',
        shuffle=False,
        partition=False,
        tts_file=TTS_TEXT,
        prompt_utt2data=PROMPT_UTT2
    )
    loader = DataLoader(dataset, batch_size=None, num_workers=0)

    with open(wav_scp, 'w') as f_wav, open(rtf_txt, 'w') as f_rtf:
        rtf_list = []
        start_all = time.time()
        with torch.no_grad():
            for _, batch in tqdm(enumerate(loader), desc=f'[{mode}]'):
                uttid = batch['utts'][0]
                # move to GPU/CPU
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                for k in ['text_token', 'text_token_len',
                          'tts_text_token', 'tts_text_token_len',
                          'speech_token', 'speech_token_len',
                          'speech_feat', 'speech_feat_len',
                          'utt_embedding', 'spk_embedding']:
                    if k in batch:
                        batch[k] = batch[k].to(device)

                # 根据模式构造输入 dict
                if mode == 'sft':
                    model_input = {
                        'text':               batch['tts_text_token'],
                        'text_len':           batch['tts_text_token_len'],
                        'llm_embedding':      batch['spk_embedding'],
                        'flow_embedding':     batch['spk_embedding'],
                        'use_head':           1,
                        'have_kv_cache':      HAVE_KV_CACHE,
                    }
                else:  # zero_shot
                    model_input = {
                        'text':                         batch['tts_text_token'],
                        'text_len':                     batch['tts_text_token_len'],
                        'prompt_text':                  batch['text_token'],
                        'prompt_text_len':              batch['text_token_len'],
                        'llm_prompt_speech_token':      batch['speech_token'],
                        'llm_prompt_speech_token_len':  batch['speech_token_len'],
                        'flow_prompt_speech_token':     batch['speech_token'],
                        'flow_prompt_speech_token_len': batch['speech_token_len'],
                        'prompt_speech_feat':           batch['speech_feat'],
                        'prompt_speech_feat_len':       batch['speech_feat_len'],
                        'llm_embedding':                batch['utt_embedding'],
                        'flow_embedding':               batch['utt_embedding'],
                        'use_head':                     1,
                        'have_kv_cache':                HAVE_KV_CACHE,
                    }

                # 实际推理
                start = time.time()
                tts_wavs   = []
                tts_tokens = []
                for out in model.tts(**model_input):
                    tts_wavs.append(out['tts_speech'])
                    tts_tokens.append(out['tts_speech_token'])
                end = time.time()

                # 拼接、保存
                speech = torch.concat(tts_wavs, dim=1)
                tokens = torch.concat(tts_tokens, dim=1)
                T = tokens.shape[1]
                real_time = end - start
                rtf = real_time * (SAMPLE_RATE/len(tokens))  # approx
                f_rtf.write(f"{uttid} {rtf:.4f}\n")

                wav_path = os.path.join(RESULT_ROOT, mode, f"{uttid}.wav")
                torchaudio.save(wav_path, speech.cpu(), SAMPLE_RATE, backend='soundfile')
                f_wav.write(f"{uttid} {wav_path}\n")
        total = time.time() - start_all
        avg_rtf = sum(rtf_list)/len(rtf_list) if rtf_list else 0
        f_rtf.write(f"Average RTF: {avg_rtf:.4f}\n")
        f_rtf.write(f"Total time: {total:.1f}s\n")

def main():
    # 1) 全局随机种子
    set_seed(SEED)

    # 2) 日志
    logging.basicConfig(level=logging.DEBUG,
                        format='%(asctime)s %(levelname)s %(message)s')

    # 3) 加载模型、权重
    model, cfg = load_model(CONFIG)
    model.load(LLM_MODEL, FLOW_MODEL, HIFI_MODEL)
    # model.to('cuda' if torch.cuda.is_available() else 'cpu').eval()

    # 4) 对每个模式进行推理
    for mode in MODE_LIST:
        logging.info(f"=== start inference mode={mode} ===")
        infer_one_mode(model, cfg, mode)
        logging.info(f"=== done  inference mode={mode} ===\n")

if __name__ == '__main__':
    main()