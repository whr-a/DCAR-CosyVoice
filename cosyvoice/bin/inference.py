# Copyright (c) 2024 Alibaba Inc (authors: Xiang Lyu)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import print_function

import argparse
import logging
logging.getLogger('matplotlib').setLevel(logging.WARNING)
import os
import torch
from torch.utils.data import DataLoader
import torchaudio
from hyperpyyaml import load_hyperpyyaml
from tqdm import tqdm
from cosyvoice.cli.model import CosyVoiceModel, CosyVoice2Model
from cosyvoice.dataset.dataset import Dataset
import random
import numpy as np
import time

def get_args():
    parser = argparse.ArgumentParser(description='inference with your model')
    parser.add_argument('--config', required=True, help='config file')
    parser.add_argument('--use_head', type=int, default=-1, required=False, help='use head')
    parser.add_argument('--seed', type=int, default=42, required=True, help='seed')
    parser.add_argument('--have_kv_cache', type=int, default=1, required=True, help='have_kv_cache')
    parser.add_argument('--prompt_data', required=True, help='prompt data file')
    parser.add_argument('--prompt_utt2data', required=True, help='prompt data file')
    parser.add_argument('--tts_text', required=True, help='tts input file')
    parser.add_argument('--qwen_pretrain_path', required=False, help='qwen pretrain path')
    parser.add_argument('--llm_model', required=True, help='llm model file')
    parser.add_argument('--flow_model', required=True, help='flow model file')
    parser.add_argument('--hifigan_model', required=True, help='hifigan model file')
    parser.add_argument('--mode',
                        default='sft',
                        choices=['sft', 'zero_shot'],
                        help='inference mode')
    parser.add_argument('--result_dir', required=True, help='asr result file')
    args = parser.parse_args()
    print(args)
    return args


def main():
    args = get_args()
    logging.basicConfig(level=logging.DEBUG,
                        format='%(asctime)s %(levelname)s %(message)s')

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Init cosyvoice models from configs
    use_cuda = torch.cuda.is_available()
    device = torch.device('cuda' if use_cuda else 'cpu')
    try:
        with open(args.config, 'r') as f:
            configs = load_hyperpyyaml(f, overrides={'qwen_pretrain_path': args.qwen_pretrain_path})
        model = CosyVoice2Model(configs['llm'], configs['flow'], configs['hift'])
    except Exception:
        try:
            with open(args.config, 'r') as f:
                configs = load_hyperpyyaml(f)
            model = CosyVoiceModel(configs['llm'], configs['flow'], configs['hift'])
        except Exception:
            raise TypeError('no valid model_type!')

    model.load(args.llm_model, args.flow_model, args.hifigan_model)
    test_dataset = Dataset(args.prompt_data, data_pipeline=configs['data_pipeline'], mode='inference', shuffle=False, partition=False,
                           tts_file=args.tts_text, prompt_utt2data=args.prompt_utt2data)
    test_data_loader = DataLoader(test_dataset, batch_size=None, num_workers=0)

    sample_rate = configs['sample_rate']
    if args.have_kv_cache == 0:
        have_kv_cache = False
    else:
        have_kv_cache = True
    del configs
    os.makedirs(args.result_dir, exist_ok=True)
    fn = os.path.join(args.result_dir, 'wav.scp')
    f = open(fn, 'w')
    rtf_txt      = os.path.join(f"{args.result_dir}/..", f"rtf{args.mode}.txt")
    rf = open(rtf_txt, "w")
    rtf_list = []
    all_start_time = time.time()
    with torch.no_grad():
        for _, batch in tqdm(enumerate(test_data_loader)):
            # print("\n数据形状信息:")
            # print(f"text_token.shape: {batch['text_token'].shape}")
            # print(f"text_token_len.shape: {batch['text_token_len'].shape}")
            # print(f"tts_text_token.shape: {batch['tts_text_token'].shape}")
            # print(f"tts_text_token_len.shape: {batch['tts_text_token_len'].shape}")
            # print(f"speech_token.shape: {batch['speech_token'].shape}")
            # print(f"speech_token_len.shape: {batch['speech_token_len'].shape}")
            # print(f"speech_feat.shape: {batch['speech_feat'].shape}")
            # print(f"speech_feat_len.shape: {batch['speech_feat_len'].shape}")
            # print(f"utt_embedding.shape: {batch['utt_embedding'].shape}")
            # print(f"spk_embedding.shape: {batch['spk_embedding'].shape}")
            # print(f"tts_index: {tts_index} (类型: {type(tts_index)})")
            # print(1/0)
            utts = batch["utts"]
            uttid = batch["utts"][0]
            assert len(utts) == 1, "inference mode only support batchsize 1"
            text_token = batch["text_token"].to(device)
            text_token_len = batch["text_token_len"].to(device)
            tts_index = batch["tts_index"]
            tts_text_token = batch["tts_text_token"].to(device)
            tts_text_token_len = batch["tts_text_token_len"].to(device)
            speech_token = batch["speech_token"].to(device)
            speech_token_len = batch["speech_token_len"].to(device)
            speech_feat = batch["speech_feat"].to(device)
            speech_feat_len = batch["speech_feat_len"].to(device)
            utt_embedding = batch["utt_embedding"].to(device)
            spk_embedding = batch["spk_embedding"].to(device)

            if args.mode == 'sft':
                model_input = {'text': tts_text_token, 'text_len': tts_text_token_len,
                               'llm_embedding': spk_embedding, 'flow_embedding': spk_embedding,
                               'use_head': args.use_head, 'have_kv_cache': have_kv_cache}
            else:
                model_input = {'text': tts_text_token, 'text_len': tts_text_token_len,
                               'prompt_text': text_token, 'prompt_text_len': text_token_len,
                               'llm_prompt_speech_token': speech_token, 'llm_prompt_speech_token_len': speech_token_len,
                               'flow_prompt_speech_token': speech_token, 'flow_prompt_speech_token_len': speech_token_len,
                               'prompt_speech_feat': speech_feat, 'prompt_speech_feat_len': speech_feat_len,
                               'llm_embedding': utt_embedding, 'flow_embedding': utt_embedding,
                               'use_head': args.use_head, 'have_kv_cache': have_kv_cache}
            start_time = time.time()
            tts_speeches = []
            tts_speech_token = []
            for model_output in model.tts(**model_input):
                tts_speeches.append(model_output['tts_speech'])
                tts_speech_token.append(model_output['tts_speech_token'])
            end_time   = time.time()
            real_time  = end_time - start_time
            tts_speeches = torch.concat(tts_speeches, dim=1)
            tts_speech_token = torch.concat(tts_speech_token, dim=1)
            T = tts_speech_token.shape[1]
            rtf = real_time * 50.0 / T
            # print("rtf:", rtf)
            rtf_list.append(rtf)
            rf.write(f"{uttid} {rtf:.4f}\n")

            tts_key = '{}'.format(utts[0])
            tts_fn = os.path.join(args.result_dir, '{}.wav'.format(tts_key))
            torchaudio.save(tts_fn, tts_speeches, sample_rate=sample_rate, backend='soundfile')
            f.write('{} {}\n'.format(tts_key, tts_fn))
            f.flush()
    f.close()
    avg_rtf = sum(rtf_list) / len(rtf_list)
    rf.write(f"Average RTF: {avg_rtf:.4f}\n")
    all_end_time = time.time()
    total_time = all_end_time - all_start_time
    rf.write(f"total_time: {total_time}\n")
    rf.close()
    logging.info('Result wav.scp saved in {}'.format(fn))


if __name__ == '__main__':
    main()
