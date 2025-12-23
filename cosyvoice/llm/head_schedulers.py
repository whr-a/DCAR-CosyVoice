import random
from typing import Dict, Iterator, List, Tuple, Union, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence, unpad_sequence
from cosyvoice.llm.utils import topk_sampling
import time
from cosyvoice.transformer.encoder_layer import TransformerEncoderLayer
from cosyvoice.transformer.attention import MultiHeadedAttention
from cosyvoice.transformer.positionwise_feed_forward import PositionwiseFeedForward
from cosyvoice.utils.common import IGNORE_ID
from cosyvoice.utils.mask import make_pad_mask, subsequent_mask, reverse_subsequent_mask
# Optional import to avoid circular deps.
# from cosyvoice.cli.model import CosyVoiceModel

from cosyvoice.llm.llm import MultiheadTransformerLM, ResBlock

class BiasedPolicy(nn.Module):
    def __init__(self, mtp_llm_model):
        super().__init__()
        self.mtp = mtp_llm_model
        params = self.mtp.module.parameters() if hasattr(self.mtp, "module") else self.mtp.parameters()
        for p in params:
            p.requires_grad = False

        self.res = TransformerEncoderLayer(
                mtp_llm_model.llm_output_size, 
                self_attn = MultiHeadedAttention( # can change to RelPositionMultiHeadedAttention
                    n_head=8,
                    n_feat=mtp_llm_model.llm_output_size,
                    dropout_rate=0.1
                ),
                feed_forward = PositionwiseFeedForward(
                    idim = mtp_llm_model.llm_output_size,
                    hidden_units = mtp_llm_model.llm_output_size * 4,
                    dropout_rate = 0.1,
                    activation = torch.nn.ReLU()
                ),
                dropout_rate=0.1,
                normalize_before=False # keep the same to valle GRPO
            )
        self.head = nn.Linear(mtp_llm_model.llm_output_size, mtp_llm_model.add_heads+1)

    def forward(self, x, x_lens, y, y_lens, embedding, device, return_attn=False):
        batch = dict()
        batch['text_token'] = x
        batch['text_token_len'] = x_lens
        batch['speech_token'] = y
        batch['speech_token_len'] = y_lens
        batch['embedding'] = embedding

        hidden_states, mtp_loss, text_len, speech_len, lm_input_len = self.mtp(
                batch = batch,
                return_hidden_states=True,
                device = device
            )
        batch_size = hidden_states.shape[0]
        seq_len = hidden_states.size(1)
        hiddens = unpad_sequence(hidden_states, lm_input_len, batch_first=True)
        hiddens_speech_part = [hiddens[i][-speech_len[i]: ,:] for i in range(len(hiddens))]
        hiddens_speech_part = pad_sequence(hiddens_speech_part, batch_first=True, padding_value=IGNORE_ID)
        speech_max_len = speech_len.max()

        tri_mask = reverse_subsequent_mask(speech_max_len).unsqueeze(0)
        tri_mask = tri_mask.repeat(batch_size, 1, 1).to(device)
        # TODO: verify mask shape against hidden_states.
        pos_emb = torch.zeros((0), dtype=torch.bool) # no use

        policy_hidden, test_mask, _, _ = self.res(
                x=hiddens_speech_part,
                mask=tri_mask,
                pos_emb=pos_emb
                # return_attn=True
            )
        logits = self.head(policy_hidden)
        # if return_attn:
        #     return attn_w
        return logits

    def inference(
            self,
            text: torch.Tensor,
            text_len: torch.Tensor,
            prompt_text: torch.Tensor,
            prompt_text_len: torch.Tensor,
            prompt_speech_token: torch.Tensor,
            prompt_speech_token_len: torch.Tensor,
            embedding: torch.Tensor,
            sampling: int = 25,
            max_token_text_ratio: float = 20,
            min_token_text_ratio: float = 2,
            temperature: float = 1.0,
            forced_schedule=None,
    ):
        device = text.device
        # if text.dim() != prompt_text.dim():
        #     text = text.squeeze(1)
        # if embedding.dim() == 3:
        #     embedding = embedding.squeeze(1)
        text = torch.concat([prompt_text, text], dim=1)
        text_len += prompt_text_len
        text = self.mtp.text_embedding(text)

        # 1. encode text
        text, text_len = self.mtp.encode(text, text_len)

        # 2. encode embedding
        if embedding.shape[0] != 0:
            embedding = F.normalize(embedding, dim=1)
            embedding = self.mtp.spk_embed_affine_layer(embedding)
            embedding = embedding.unsqueeze(dim=1)
        else:
            embedding = torch.zeros(1, 0, self.mtp.llm_input_size, dtype=text.dtype).to(device).to(text.dtype)

        # 3. concat llm_input
        sos_eos_emb = self.mtp.llm_embedding.weight[self.mtp.sos_eos].reshape(1, 1, -1)
        task_id_emb = self.mtp.llm_embedding.weight[self.mtp.task_id].reshape(1, 1, -1)
        if prompt_speech_token_len != 0:
            prompt_speech_token_emb = self.mtp.speech_embedding(prompt_speech_token)
        else:
            prompt_speech_token_emb = torch.zeros(1, 0, self.mtp.llm_input_size, dtype=text.dtype).to(device)

        lm_input = torch.concat([sos_eos_emb, embedding, text, task_id_emb, prompt_speech_token_emb], dim=1)

        prefix_length = sos_eos_emb.size(1) + embedding.size(1) + text.size(1) + task_id_emb.size(1)


        # 4. cal min/max_length
        min_len = int((text_len - prompt_text_len) * min_token_text_ratio)
        max_len = int((text_len - prompt_text_len) * max_token_text_ratio)

        schedule_nums = []
        entropy_list = []

        # 5. step by step decode
        out_tokens = []
        offset = 0
        att_cache, cnn_cache = torch.zeros((0, 0, 0, 0), device=lm_input.device), torch.zeros((0, 0, 0, 0), device=lm_input.device)
        res_att_cache, res_cnn_cache = torch.zeros((0, 0, 0, 0), device=lm_input.device), torch.zeros((0, 0, 0, 0), device=lm_input.device)
        current_pos = 0
        total = 0
        ret_tokens = []
        
        while current_pos < max_len:
            y_pred, att_cache, cnn_cache = self.mtp.llm.forward_chunk(lm_input, offset=offset, required_cache_size=-1,
                                                                  att_cache=att_cache, cnn_cache=cnn_cache,
                                                                  att_mask=torch.tril(torch.ones((1, lm_input.shape[1], lm_input.shape[1]),
                                                                                                 device=lm_input.device)).to(torch.bool))
            
            logits_list = []
            logits_base = self.mtp.llm_decoder(y_pred[:, -1]).log_softmax(dim=-1)
            logits_list.append(logits_base)
            xx = time.time()
            if forced_schedule is None:
                mask = torch.zeros((0, 0, 0), dtype=torch.bool) # all zero mask 
                pos_emb = torch.zeros((0), dtype=torch.bool) # no use
                if res_att_cache.numel() == 0: # first time to infer
                    ret_x, _, res_att_cache, res_cnn_cache = self.res(y_pred[:, prefix_length - 1:], mask, pos_emb, att_cache=res_att_cache, cnn_cache=res_cnn_cache)
                else:
                    ret_x, _, res_att_cache, res_cnn_cache = self.res(y_pred, mask, pos_emb, att_cache=res_att_cache, cnn_cache=res_cnn_cache)
                schedule_policy = topk_sampling(
                    self.head(ret_x[:, -1]), top_k=1, top_p=1.0, temperature=temperature
                )
                schedule_num = schedule_policy[0].item()
            else:
                schedule_num = random.choice(forced_schedule)
            yy = time.time()
            total = total + yy - xx
            schedule_nums.append(schedule_num)
            entropy_list.append((-F.softmax(logits_base)*F.log_softmax(logits_base)).sum().item())
            use_head = schedule_num
            
            if self.mtp.add_heads > 0:
                for i in range(schedule_num):
                    add_logits = self.mtp.add_predict_layers[i](y_pred[:, -1])
                    add_entropy = (-F.softmax(add_logits)*F.log_softmax(add_logits)).sum().item()
                    entropy_list.append(add_entropy)                 
                    logits_list.append(add_logits)

            new_tokens = []
            stop_flag = False
            for head_idx, logits in enumerate(logits_list):
                logp = logits
                if current_pos == 0:
                    logp[:, self.mtp.speech_token_size] = -float('inf')

                top_id = self.mtp.sampling_ids(
                    logp.squeeze(dim=0),
                    out_tokens, 
                    sampling=sampling, 
                    ignore_eos=(current_pos + head_idx < min_len)
                ).item()
                
                if top_id == self.mtp.speech_token_size:
                    stop_flag = True
                    break
                out_tokens.append(top_id)
                new_tokens.append(top_id)
                current_pos += 1
                if current_pos >= max_len:
                    stop_flag = True
                    break

            for token in new_tokens:
                ret_tokens.append(token)

            if stop_flag:
                break
            offset += lm_input.size(1)

            token_embs = []
            for token in new_tokens:
                token_emb = self.mtp.speech_embedding.weight[token].reshape(1, 1, -1)
                token_embs.append(token_emb)
            lm_input = torch.cat(token_embs, dim=1)
        # print("total_schtime",total)
        return ret_tokens, schedule_nums, entropy_list