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

def init_model(llm, checkpoint, ckpt_dir, gt_wavscp, gt_textscp, device):
    global asr_model, normalizer, utt2wav, utt2tran
    asr_model = nemo_asr.models.ASRModel.restore_from("/hpc_stor03/sjtu_home/bohan.li/.cache/torch/NeMo/NeMo_1.23.0/stt_en_fastconformer_transducer_large/74b4e49a2b22465da737dd5345767e61/stt_en_fastconformer_transducer_large.nemo")
    asr_model.eval().to(device)
    normalizer = EnglishTextNormalizer()
    with open(gt_wavscp, 'r') as f:
        utt2wav = dict([(line.strip().split(maxsplit=1)[0], line.strip().split(maxsplit=1)[1]) for line in tqdm(f.readlines(), desc="building wavscp")])
    with open(gt_textscp, 'r') as f:
        utt2tran = dict([(line.strip().split(maxsplit=1)[0], line.strip().split(maxsplit=1)[1]) for line in tqdm(f.readlines(), desc="building transcripts")])

    llm.load_state_dict(torch.load(checkpoint, map_location=device), strict=True)
    model = BiasedPolicy(llm)
    torch.save(model.state_dict(), f'{ckpt_dir}/ref.pt')
    torch.save(model.state_dict(), f'{ckpt_dir}/old.pt')
def load_ckpt(checkpoint, device):
    if not checkpoint:
        return None

    model = torch.load(checkpoint, map_location=device)
    return model

def save_and_update(ckpt_dir, epoch, device):
    model = load_ckpt(f'{ckpt_dir}/old.pt', device=device)
    torch.save(model, f'{ckpt_dir}/ref.pt')
    torch.save(model, f'{ckpt_dir}/epoch-{epoch}.pt')

def infer_batch(out_range, save_dir, ckpt_dir, batch_size, batch_idx, group_size, train_data, grpo_model, lamb, tot_num, mode, device):
    global prompt_infos
    grpo_model.load_policy(f'{ckpt_dir}/old.pt')
    grpo_model.set_policy_eval()
    prompt_infos = []
    # uttids_list = list(utt2path.keys())
    # uttids = uttids_list[batch_idx*batch_size:] if (batch_idx+1)*batch_size > len(uttids_list) else uttids_list[batch_idx*batch_size:(batch_idx+1)*batch_size]
    # iter_num = tot_num - batch_idx*batch_size if (batch_idx+1)*batch_size > tot_num else batch_size
    # iter_num = 100
    batch_train_data = train_data[batch_idx*batch_size:] if (batch_idx+1)*batch_size > tot_num else train_data[batch_idx*batch_size:(batch_idx+1)*batch_size]
    
    wers = []

    for idx, batch in tqdm(enumerate(batch_train_data)):
        utts = batch["utts"]
        assert len(utts) == 1, "inference mode only support batchsize 1"
        uttid = utts[0][0]
        text_token = batch["text_token"].to(device).squeeze(0)
        text_token_len = batch["text_token_len"].to(device).squeeze(0)
        tts_index = batch["tts_index"]  # 非张量
        tts_text_token = batch["tts_text_token"].to(device).squeeze(0)
        tts_text_token_len = batch["tts_text_token_len"].to(device).squeeze(0)
        speech_token = batch["speech_token"].to(device).squeeze(0)
        speech_token_len = batch["speech_token_len"].to(device).squeeze(0)
        speech_feat = batch["speech_feat"].to(device).squeeze(0)
        speech_feat_len = batch["speech_feat_len"].to(device).squeeze(0)
        utt_embedding = batch["utt_embedding"].to(device).squeeze(0)
        spk_embedding = batch["spk_embedding"].to(device).squeeze(0)

        if mode == 'sft':
            model_input = {'text': tts_text_token, 'text_len': tts_text_token_len,

                        'prompt_text': torch.zeros(1, 0, dtype=torch.int32).to(device), 'prompt_text_len': torch.tensor([0]).to(device),
                        'llm_prompt_speech_token': torch.zeros(1, 0, dtype=torch.int32).to(device), 'llm_prompt_speech_token_len': torch.tensor([0]).to(device),

                        'llm_embedding': spk_embedding, 'flow_embedding': spk_embedding}
        else:
            model_input = {'text': tts_text_token, 'text_len': tts_text_token_len,
                        'prompt_text': text_token, 'prompt_text_len': text_token_len,
                        'llm_prompt_speech_token': speech_token, 'llm_prompt_speech_token_len': speech_token_len,
                        'flow_prompt_speech_token': speech_token, 'flow_prompt_speech_token_len': speech_token_len,
                        'prompt_speech_feat': speech_feat, 'prompt_speech_feat_len': speech_feat_len,
                        'llm_embedding': utt_embedding, 'flow_embedding': utt_embedding}
        
        utt_paths = []
        act_paths = []
        rewards = []
        with torch.no_grad():
            for i in range(group_size):
                print(f"in group: {i}")
                tts_speeches = []
                tts_speech_token = []
                schedule_nums = []
                entropy_list = []
                model_input_i = {**model_input, 'forced_schedule': [i] if i < 7 and i not in out_range else None}
                model_outputs = grpo_model.tts(**model_input_i)
                for model_output in model_outputs:
                    tts_speeches.append(model_output['tts_speech'])
                    tts_speech_token.append(model_output['tts_speech_token'])
                    schedule_nums.append(model_output['schedule_nums'])
                    entropy_list.append(model_output['entropy_list'])
                tts_speeches = torch.concat(tts_speeches, dim=1)
                tts_speech_token = torch.concat(tts_speech_token, dim=1)
                schedule_nums = schedule_nums[0]
                entropy_list = entropy_list[0]
                os.makedirs(f"{save_dir}/wav", exist_ok=True)
                
                torchaudio.save(f"{save_dir}/wav/tmp.wav", tts_speeches, sample_rate=22050, backend='soundfile')
                transcript = asr_model.transcribe([f"{save_dir}/wav/tmp.wav", utt2wav[uttid]], batch_size=1)
                wer_gen = jiwer.compute_measures([normalizer(utt2tran[uttid])], [normalizer(transcript[0].text)])["wer"]
                wer_gt = jiwer.compute_measures([normalizer(utt2tran[uttid])], [normalizer(transcript[1].text)])["wer"]
                wers.append(wer_gen)

                profile_rewards = [schedule_nums.count(i)*(i+1)/tts_speech_token.size(1) for i in out_range]
                print(profile_rewards)
                
                reward = (1-np.log((wer_gen-wer_gt)+1)) - lamb*sum(profile_rewards)/len(profile_rewards)
                
                print(schedule_nums)
                print(reward)
                rewards.append(reward)
                torch.save(tts_speech_token[0, :], f"{save_dir}/{idx}-{i}.pt")
                utt_paths.append(f"{save_dir}/{idx}-{i}.pt")
                torch.save(torch.tensor(schedule_nums), f"{save_dir}/{idx}-actions-{i}.pt")
                act_paths.append(f"{save_dir}/{idx}-actions-{i}.pt")
            
        if len(set(rewards)) == 1:
            continue    


        info = {
                    "utterence":uttid, 
                    "infos":
                    {
                        # 'text_tokens':' '.join(map(str, text_tokens[0].tolist())), 
                        # 'audio_prompt': f"{save_dir}/{idx}-prompt.pt", 
                        'model_input': model_input,
                        'generated_tokens': [path for path in utt_paths], 
                        'actions': [path for path in act_paths],
                        'rewards': [reward for reward in rewards]
                    }
                }
        prompt_infos.append(info)
    # with open(f'{save_dir}/buffer.json', 'w') as f:
    #     json.dump(infos, f, ensure_ascii=False, indent=4)
    return wers
def rollout(
    info,
    group_size,
):

    text = info["model_input"]['text']
    text_len = info["model_input"]['text_len']
    prompt_text = info["model_input"]['prompt_text']
    prompt_text_len = info["model_input"]['prompt_text_len']
    llm_prompt_speech_token = info["model_input"]['llm_prompt_speech_token']
    llm_prompt_speech_token_len = info["model_input"]['llm_prompt_speech_token_len']
    llm_embedding = info["model_input"]['llm_embedding']
    
    combined_text = torch.concat([text, prompt_text], dim=1)
    combined_text_len = text_len + prompt_text_len
    combined_text = combined_text.repeat(group_size, 1)
    combined_text_len = combined_text_len.repeat(group_size)
    llm_prompt_speech_token = llm_prompt_speech_token.repeat(group_size, 1)
    llm_prompt_speech_token_len = llm_prompt_speech_token_len.repeat(group_size)
    llm_embedding = llm_embedding.repeat(group_size, 1)

    generated_tokens = []
    generated_lens = []
    for path in info["generated_tokens"]:
        if len(generated_tokens) == group_size:
            break
        generated_tokens.append(torch.load(path))
        generated_lens.append(generated_tokens[-1].size(-1))
    
    generated_tokens = pad_sequence(generated_tokens, batch_first=True, padding_value=0)
    generated_lens = torch.tensor(generated_lens)
    actions = []
    for path in info["actions"]:
        if len(actions) == group_size:
            break
        actions.append(torch.load(path))
    rewards = []
    for reward in info["rewards"]:
        if len(rewards) == group_size:
            break
        rewards.append(reward)
    rewards = torch.tensor(rewards, dtype=torch.float32).unsqueeze(-1)

    return dict(
        text=combined_text,
        audio_prompt=llm_prompt_speech_token,
        generated_tokens=generated_tokens,
        x_lens=combined_text_len,
        y_lens=generated_lens+llm_prompt_speech_token.shape[-1],
        embedding = llm_embedding, 
        actions=actions,
        rewards=rewards
    )    

def init_rng(seed: int) -> torch.Generator:
    random.seed(seed)
    return torch.manual_seed(seed)

def group_advantages(returns: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return (returns - returns.mean()) / (returns.std() + eps)

def sequences_log_probs(
    model,
    x,
    x_lens,
    y,
    y_lens,
    embedding, 
    actions,
) -> torch.Tensor:
    model.mtp.eval()
    logits = model(
        x, x_lens, y, y_lens, embedding, infer_device
    )
    b = len(actions)
    expand_actions = torch.zeros((b, logits.size(1)), dtype=x.dtype, device=x.device)
    expand_mask = torch.zeros((b, logits.size(1)), dtype=torch.bool, device=x.device)
    # start[0] = 0
    # start[i] = start[i‑1] + (x[i‑1] + 1)
    for i, action in enumerate(actions):    
        action = action.to(x.device)
        shift = torch.cat([torch.zeros(1, dtype=x.dtype, device=x.device),
                        action[:-1] + 1]).cumsum(0)
        if shift[-1] >= expand_actions.size(-1):
            shift = shift[:-1]
            action = action[:-1]
        expand_actions[i, shift] = action
        expand_mask[i, shift] = True
    log_probs = sequence_log_probs_from_logits(
        logits=logits.to(torch.float32),
        output_ids=expand_actions,
    )
    return log_probs, expand_mask

def sequence_log_probs_from_logits(
    logits: torch.tensor, output_ids: torch.tensor
) -> torch.Tensor:
    log_prob = F.log_softmax(logits, dim=-1)
    return log_prob.gather(dim=-1, index=output_ids.unsqueeze(-1)).squeeze(-1)


def train_batch(save_dir, ckpt_dir, group_size,
     train_data, model, ref_model, tot_num, epoch, batch_idx, device):
    seed = 42
    train_batch_size = 4
    lr = 2e-6
    clip_eps = 0.2
    # rollouts_per_step = 3
    epochs_per_step = 1
    max_norm = 1.0  # gradient clipping
    kl_weight = epoch / 10

    cpu_device = torch.device("cpu")
    init_rng(seed)
    
    optimizer = optim.Adam(model.parameters(), lr=lr)

    ref_model.to(device).eval()
    model.train()

    replay_buffer = ReplayBuffer()
    objective = GRPOLoss(clip_eps=clip_eps, kl_weight=kl_weight)
    # with open(f"{save_dir}/buffer.json") as f:
    #     prompt_infos = json.load(f)
    for prompt_batch in prompt_infos:
        rollout_returns = []
        with torch.no_grad():
            info_dict = rollout(
                prompt_batch["infos"],
                group_size
            )
            text_tokens = info_dict["text"].to(device)
            audio_prompt = info_dict["audio_prompt"].to(device)
            generated_tokens = info_dict["generated_tokens"].to(device)
            x_lens = info_dict["x_lens"].squeeze(-1).to(device)
            y_lens = info_dict["y_lens"].to(device)
            embedding = info_dict["embedding"].to(device)
            actions = info_dict["actions"]
            rewards = info_dict["rewards"].to(device)
            audio_tokens = torch.concat([audio_prompt, generated_tokens], dim=-1)

            # print(
            #     f"rollout q='{q}', a='{a}', returns={returns.sum().item():.2f}, replay_buffer_size={len(replay_buffer)}, sequence_ids={sequence_ids.shape}"
            # )
            rollout_returns.append(rewards.cpu())

            advantages = group_advantages(rewards)

            log_probs, action_mask = sequences_log_probs(
                model=model,
                x=text_tokens,
                y=audio_tokens,
                x_lens=x_lens,
                y_lens=y_lens,
                embedding = embedding, 
                actions=actions
            )
            log_probs_ref, _ = sequences_log_probs(
                model=ref_model,
                x=text_tokens,
                y=audio_tokens,
                x_lens=x_lens,
                y_lens=y_lens,
                embedding = embedding, 
                actions=actions
            )
            kl = approx_kl_divergence(
                log_probs=log_probs,
                log_probs_ref=log_probs_ref,
                action_mask=action_mask,
            )

            experience = Experience(
                texts=text_tokens,
                audios=audio_tokens.squeeze(-1),
                x_lens=x_lens.unsqueeze(-1),
                y_lens=y_lens.unsqueeze(-1),
                embedding = embedding, 
                action_log_probs=log_probs,
                log_probs_ref=log_probs_ref,
                rewards=rewards,
                advantages=advantages,
                action_mask=action_mask,
                actions=actions,
                kl=kl,
            )
            replay_buffer.append(experience.to(cpu_device))

        torch.cuda.empty_cache()
        episode_return_sum = torch.stack(rollout_returns).sum()
        print(f"returns of step: {episode_return_sum:.4f}")
    if len(replay_buffer) == 0:
        return
    experience_sampler = DataLoader(
        replay_buffer,
        batch_size=train_batch_size,
        shuffle=True,
        drop_last=True,
        collate_fn=join_experience_batch,
    )

    for step_epoch in range(epochs_per_step):
        model.train()

        for exp in experience_sampler:
            exp: Experience

            exp = exp.to(device)

            optimizer.zero_grad()

            log_probs, _ = sequences_log_probs(
                model, 
                x=exp.texts,
                y=exp.audios,
                x_lens=exp.x_lens.squeeze(-1),
                y_lens=exp.y_lens.squeeze(-1),
                embedding = exp.embedding, 
                actions=exp.actions
            )

            loss, kl = objective(log_probs=log_probs, experience=exp)

            if not loss.isfinite():
                print(f"Loss not finite, skipping backward, loss={loss}")
                print(f"experience.advantages={experience.advantages}")
                continue

            loss.backward()
            grad_norm = clip_grad_norm_(model.parameters(), max_norm=max_norm)
            print(f"{step_epoch}: loss={loss}, kl={kl: .4f}, grad_norm={grad_norm: .4f}")
            # wandb.log({"kl": kl, "grad_norm": grad_norm})

            optimizer.step()


    torch.save(model.state_dict(), f"{ckpt_dir}/old.pt")
    if batch_idx % 5 == 0:
        torch.save(model.state_dict(), f"{ckpt_dir}/epoch-{epoch}-batch-{batch_idx}.pt")


def run():
    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    prompt_data = "/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/GRPO/data/parquet/data.list"
    tts_text = "/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/GRPO/data/text.json"
    prompt_utt2data = "/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/GRPO/data/parquet/utt2data.list"
    gt_wavscp = "/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/GRPO/data/wav.scp"
    gt_textscp = "/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/GRPO/data/text"
    mode = 'zero_shot'
    lamb = 0.1
    tts_type = "cosyvoice.mtp6"
    trainset = "tiny_grpo_train"
    experiment_setting = "_zero_shot_reward12_test"
    pretrained_model_dir="/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/pretrained_models/CosyVoice-300M"
    llm_model_path = "/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/exp/cosyvoice_6addhead/llm/torch_ddp/llm_ep20.pt"
    flow_model_path = f"{pretrained_model_dir}/flow.pt"
    hifigan_model_path = f"{pretrained_model_dir}/hift.pt"
    #?
    save_dir = f"/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/GRPO/data_save/{tts_type}_{trainset}{experiment_setting}"
    ckpt_dir = f"/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/GRPO/ckpt/{tts_type}_{trainset}{experiment_setting}"

    with open("/hpc_stor03/sjtu_home/haoran.wang/Work/CosyVoice/examples/libritts/cosyvoice/conf/grpo_6head.yaml", 'r') as f:
        configs = load_hyperpyyaml(f)

    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    batch_size = 32 #change to 32!!
    batch_num = 31 #change to 31!!
    tot_num = 980
    out_range = [0, 3, 4, 5, 6]
    group_size = 2 * (7-len(out_range))
    global infer_device
    infer_device = "cuda:0"

    init_model(configs["llm"], llm_model_path, ckpt_dir, gt_wavscp, gt_textscp, infer_device)

    grpo_model = GRPOCosyVoiceModel(configs['policy'], configs['flow'], configs['hift'])
    # grpo_ref_model = GRPOCosyVoiceModel(configs['policy'], configs['flow'], configs['hift'])
    grpo_model.load_flow_hift(flow_model_path, hifigan_model_path)
    # grpo_ref_model.load_flow_hift(flow_model_path, hifigan_model_path)
    grpo_ref_policy_model = configs['policy_ref']
    num_epoch = 50
    
    test_dataset = Dataset(prompt_data, data_pipeline=configs['data_pipeline'], mode='inference', shuffle=False, partition=False,
        tts_file=tts_text, prompt_utt2data=prompt_utt2data)
    test_data_loader = DataLoader(test_dataset, batch_size=1, num_workers=0)
    test_iter = iter(test_data_loader)

    train_data = []
    for i in range(tot_num):
        train_data.append(next(test_iter))
    

    for epoch in range(num_epoch):
        if epoch > 0:
            save_and_update(ckpt_dir, epoch-1, infer_device) #check
        grpo_ref_policy_model.load_state_dict(torch.load(f'{ckpt_dir}/ref.pt', map_location=infer_device), strict=True)
        epoch_wers = []
        for batch_idx in tqdm(range(batch_num), desc=f"training epoch {epoch}..."):
            
            if tot_num < (batch_idx+1)*batch_size:
                print("GRPO finish!")
                break
            batch_wer = infer_batch(
                out_range,
                save_dir,
                ckpt_dir,
                batch_size, 
                batch_idx, 
                group_size, 
                train_data, 
                grpo_model,
                lamb,
                tot_num,
                mode, 
                infer_device, 
            )
            epoch_wers.extend(batch_wer)
            grpo_policy_model = grpo_model.policy
            train_batch(
                save_dir,
                ckpt_dir,
                group_size,
                train_data, 
                grpo_policy_model,
                grpo_ref_policy_model, 
                tot_num,
                epoch, 
                batch_idx, 
                infer_device
            )
        epoch_wer = sum(epoch_wers)/len(epoch_wers)
        with open(f"{ckpt_dir}/wer_epoch{epoch}.txt", 'w') as f:
            f.write(str(epoch_wer))

if __name__ == '__main__':
    run()
