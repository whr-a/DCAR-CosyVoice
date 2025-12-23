import argparse
import logging
import os
from pathlib import Path
import numpy as np
from tqdm import tqdm

import torch
import torchaudio
from cosyvoice.llm.head_schedulers import BiasedPolicy
from cosyvoice.cli.GRPO.grpo_model import GRPOCosyVoiceModel
from nemo.collections.common.tokenizers import SentencePieceTokenizer
import kaldiio
import json
# from valle.models.GRPO.ctx_vec2wav.utils import load_model
from cosyvoice.cli.GRPO.normalizers.english import EnglishTextNormalizer
from cosyvoice.dataset.dataset import Dataset
import nemo.collections.asr as nemo_asr
import jiwer
import soundfile as sf
import sys
import random

from torch.nn.utils.rnn import pad_sequence, unpad_sequence
from hyperpyyaml import load_hyperpyyaml
from collections.abc import Callable
from typing import Any, Iterator, Optional
import torch.optim as optim
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

from cosyvoice.cli.GRPO.loss import approx_kl_divergence, GRPOLoss
from cosyvoice.cli.GRPO.replay_buffer import ReplayBuffer, Experience, join_experience_batch
import time
def parse_args():
    parser = argparse.ArgumentParser(description="GRPO inference")
    parser.add_argument("--prompt_data",      type=str, required=True, help="path to data.list")
    parser.add_argument("--tts_text",         type=str, required=True, help="path to transcriptions.json")
    parser.add_argument("--prompt_utt2data",  type=str, required=True, help="path to utt2data.list")
    parser.add_argument("--mode",             type=str, default="sft",    help="zero_shot or sft")
    parser.add_argument("--reward",           type=str, default="123",    help="reward id")
    parser.add_argument("--epoch",            type=str, default="4",      help="which epoch to load")
    parser.add_argument("--seed",             type=int, default=42,       help="random seed")
    parser.add_argument("--tts_type",         type=str, default="cosyvoice.mtp6", help="tts type tag")
    parser.add_argument("--save_dir",         type=str, required=True,    help="output directory")
    parser.add_argument("--pretrained_model", type=str, required=True,    help="pretrained model base dir")
    parser.add_argument("--policy_model",     type=str, required=True,    help="policy model checkpoint")
    parser.add_argument("--config",           type=str, required=True,    help="grpo yaml config")
    return parser.parse_args()

def run(args):
    # os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    # prompt_data = "/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/data/test-clean/parquet/data.list"
    # tts_text = "/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/transcriptions.json"
    # prompt_utt2data = "/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/data/test-clean/parquet/utt2data.list"
    # # mode = 'zero_shot'
    # mode = 'sft'
    # reward = '123'
    # epoch = "4"
    # seed = 42
    # str_seed = str(seed)
    # tts_type = "cosyvoice.mtp6"

    # experiment_setting = f"_{mode}_reward{reward}_lr2e-6_epoch{epoch}_seed{str_seed}"
    # save_dir = f"/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/GRPO/infer/{experiment_setting[1:]}"

    # pretrained_model_dir="/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/pretrained_models/CosyVoice-300M"
    # policy_model_path = f"/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/GRPO/ckpt/cosyvoice.mtp6_tiny_grpo_train_{mode}_reward{reward}/epoch-{epoch}-batch-25.pt"
    # flow_model_path = f"{pretrained_model_dir}/flow.pt"
    # hifigan_model_path = f"{pretrained_model_dir}/hift.pt"

    # random.seed(seed)                   # Python 原生 random
    # np.random.seed(seed)                # NumPy
    # torch.manual_seed(seed)             # CPU 上的随机数
    # torch.cuda.manual_seed_all(seed)    # GPU 上的随机数（如果在 GPU 上跑的话）

    # # 保证 cudnn 算子确定性（可选，但推荐）
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False

    # with open("/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/conf/grpo_6head.yaml", 'r') as f:
    #     configs = load_hyperpyyaml(f)
    # set seeds
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # load configs
    with open(args.config, 'r') as f:
        configs = load_hyperpyyaml(f)

    # your existing code, replacing hardcoded vars with args.*
    prompt_data     = args.prompt_data
    tts_text        = args.tts_text
    prompt_utt2data = args.prompt_utt2data
    mode            = args.mode
    reward          = args.reward
    epoch           = args.epoch
    tts_type        = args.tts_type
    save_dir        = args.save_dir
    pretrained_dir  = args.pretrained_model
    policy_model_path    = args.policy_model

    flow_model_path      = os.path.join(pretrained_dir, "flow.pt")
    hifigan_model_path   = os.path.join(pretrained_dir, "hift.pt")


    # 2) Make dirs
    os.makedirs(save_dir, exist_ok=True)

    # 3) 设备 & 模型
    infer_device = "cuda:0"
    device = torch.device(infer_device)
    grpo_model = GRPOCosyVoiceModel(configs['policy'], configs['flow'], configs['hift'])
    grpo_model.load_flow_hift(flow_model_path, hifigan_model_path)
    grpo_model.load_policy(policy_model_path)
    grpo_model.set_policy_eval()  # 注意加上括号

    # 4) 数据集 & loader
    test_dataset = Dataset(
        prompt_data, 
        data_pipeline=configs['data_pipeline'], 
        mode='inference', 
        shuffle=False, 
        partition=False,
        tts_file=tts_text, 
        prompt_utt2data=prompt_utt2data
    )
    test_data_loader = DataLoader(test_dataset, batch_size=1, num_workers=0)

    # 5) 决定要跑多少条
    tot_num = 500

    # 6) 预读所有数据（可选）
    test_iter = iter(test_data_loader)
    train_data = [next(test_iter) for _ in range(tot_num)]

    # 7) 开始推理并把 schedule_nums 写到文件
    schedule_txt = os.path.join(save_dir, "schedule_nums.txt")
    rtf_txt      = os.path.join(save_dir, "rtf.txt")
    rtf_list = []
    with open(schedule_txt, "w") as f, open(rtf_txt, "w") as rf:
        for idx, batch in tqdm(enumerate(train_data), total=tot_num):
            uttid = batch["utts"][0][0]
            # 把所有 tensor 都搬到 device
            text_token        = batch["text_token"].to(device).squeeze(0)
            text_token_len    = batch["text_token_len"].to(device).squeeze(0)
            tts_text_token    = batch["tts_text_token"].to(device).squeeze(0)
            tts_text_token_len= batch["tts_text_token_len"].to(device).squeeze(0)
            speech_token      = batch["speech_token"].to(device).squeeze(0)
            speech_token_len  = batch["speech_token_len"].to(device).squeeze(0)
            speech_feat       = batch["speech_feat"].to(device).squeeze(0)
            speech_feat_len   = batch["speech_feat_len"].to(device).squeeze(0)
            utt_embedding     = batch["utt_embedding"].to(device).squeeze(0)
            spk_embedding     = batch["spk_embedding"].to(device).squeeze(0)

            # 构造输入
            if mode == 'sft':
                model_input = {
                    'text': tts_text_token, 
                    'text_len': tts_text_token_len,
                    'prompt_text': torch.zeros(1, 0, dtype=torch.int32).to(device),
                    'prompt_text_len': torch.tensor([0]).to(device),
                    'llm_prompt_speech_token': torch.zeros(1, 0, dtype=torch.int32).to(device),
                    'llm_prompt_speech_token_len': torch.tensor([0]).to(device),
                    'llm_embedding': spk_embedding,
                    'flow_embedding': spk_embedding
                }
            else:
                model_input = {
                    'text': tts_text_token,
                    'text_len': tts_text_token_len,
                    'prompt_text': text_token,
                    'prompt_text_len': text_token_len,
                    'llm_prompt_speech_token': speech_token,
                    'llm_prompt_speech_token_len': speech_token_len,
                    'flow_prompt_speech_token': speech_token,
                    'flow_prompt_speech_token_len': speech_token_len,
                    'prompt_speech_feat': speech_feat,
                    'prompt_speech_feat_len': speech_feat_len,
                    'llm_embedding': utt_embedding,
                    'flow_embedding': utt_embedding
                }
            start_time = time.time()
            model_input_i = {
                **model_input,
                'forced_schedule': None
            }
            # 推理
            model_outputs = grpo_model.tts(**model_input_i)
            
            # 收集所有 heads 的结果
            tts_speeches = []
            tts_speech_token = []
            schedule_nums = []
            entropy_list = []
            for mo in model_outputs:
                tts_speeches.append(mo['tts_speech'])
                tts_speech_token.append(mo['tts_speech_token'])
                schedule_nums.append(mo['schedule_nums'])
                entropy_list.append(mo['entropy_list'])
            end_time   = time.time()
            real_time  = end_time - start_time
            # print("real_time:", real_time)
            # 拼接
            tts_speeches = torch.concat(tts_speeches, dim=1)
            tts_speech_token = torch.concat(tts_speech_token, dim=1)
            T = tts_speech_token.shape[1]
            rtf = real_time * 50.0 / T
            # print(rtf)
            rtf_list.append(rtf)
            rf.write(f"{uttid} {rtf:.4f}\n")
            schedule_nums = schedule_nums[0]
            entropy_list = entropy_list[0]

            # 保存 wav
            wav_dir = os.path.join(save_dir, "wav")
            os.makedirs(wav_dir, exist_ok=True)
            torchaudio.save(
                os.path.join(wav_dir, f"{uttid}.wav"),
                tts_speeches, 
                sample_rate=22050, 
                backend='soundfile'
            )

            # 把 schedule_nums 写到文本里： uttid {n1,n2,...}
            nums_str = "".join(str(n) for n in schedule_nums)
            f.write(f"{uttid} {{{nums_str}}}\n")
        avg_rtf = sum(rtf_list) / len(rtf_list)
        rf.write(f"Average RTF: {avg_rtf:.4f}\n")
    
    print(f"All done! schedule_nums and RTF saved to {schedule_txt}")

if __name__ == '__main__':
    args = parse_args()
    run(args)
