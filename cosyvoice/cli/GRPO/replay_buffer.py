from dataclasses import dataclass, fields
from typing import Optional, List
from torch.nn.utils.rnn import pad_sequence, unpad_sequence

import torch
import torch.nn.functional as F


def zero_pad_sequences(
    sequences: list[torch.Tensor], side: str = "left"
) -> torch.Tensor:
    assert side in ("left", "right")
    max_len = max(seq.size(0) for seq in sequences)
    padded_sequences = []
    for seq in sequences:
        pad_len = max_len - seq.size(0)
        padding = (pad_len, 0) if side == "left" else (0, pad_len)
        padded_sequences.append(F.pad(seq, padding))
    return torch.stack(padded_sequences, dim=0)


@dataclass
class Experience:
    texts: torch.Tensor
    audios: torch.Tensor
    x_lens: Optional[torch.Tensor]
    y_lens: Optional[torch.Tensor]
    embedding: Optional[torch.Tensor]
    action_log_probs: torch.Tensor
    log_probs_ref: torch.Tensor
    rewards: Optional[torch.Tensor]
    advantages: Optional[torch.Tensor]
    action_mask:Optional[torch.Tensor]
    actions: list[torch.Tensor]
    kl: Optional[torch.Tensor] = None
    
    def to(self, device: torch.device):
        members = {}
        for field in fields(self):
            v = getattr(self, field.name)
            if isinstance(v, torch.Tensor):
                v = v.to(device=device)
            members[field.name] = v
        return Experience(**members)


def split_experience_batch(experience: Experience) -> list[Experience]:
    batch_size = experience.texts.size(0)
    batch_data = [{} for _ in range(batch_size)]
    keys = (
        "texts",
        "audios",
        "x_lens",
        "y_lens",
        "embedding",
        "action_log_probs",
        "log_probs_ref",
        "rewards",
        "advantages",
        "action_mask",
        "actions"
    )
    # unbind values using x_lens and y_lens
    for key in keys:
        value = getattr(experience, key)
        if value is None:
            vals = [None] * batch_size
        else:
            if isinstance(value, torch.Tensor):
                if key == "texts":
                    vals = []
                    for i in range(batch_size):
                        x_len = experience.x_lens[i].item()
                        vals.append(value[i, :x_len])
                elif key in {"audios", "log_probs_ref", "action_log_probs", "action_mask"}:
                    vals = []
                    for i in range(batch_size):
                        y_len = experience.y_lens[i].item()
                        vals.append(value[i, :y_len])
                else:
                    vals = torch.unbind(value)
            else:
                vals = value
        assert batch_size == len(vals)
        for i, v in enumerate(vals):
            batch_data[i][key] = v

    return [Experience(**data) for data in batch_data]


def join_experience_batch(items: list[Experience]) -> Experience:
    batch_data = {}
    keys = (
        "texts",
        "audios",
        "x_lens",
        "y_lens",
        "embedding", 
        "action_log_probs",
        "log_probs_ref",
        "rewards",
        "advantages",
        "action_mask",
        "actions"
    )
    for key in keys:
        vals = [getattr(item, key) for item in items]
        if all(v is not None for v in vals):
            data = pad_sequence(vals, batch_first=True, padding_value=0) if key != "actions" else vals
        else:
            data = None
        batch_data[key] = data
    return Experience(**batch_data)


class ReplayBuffer:
    def __init__(self, limit: int = 0) -> None:
        self.limit = limit
        self.items: list[Experience] = []

    def append(self, experience: Experience) -> None:
        items = split_experience_batch(experience)
        self.items.extend(items)
        if self.limit > 0:
            samples_to_remove = len(self.items) - self.limit
            if samples_to_remove > 0:
                self.items = self.items[samples_to_remove:]

    def clear(self) -> None:
        self.items.clear()

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Experience:
        return self.items[idx]

# class RepalyBuffer:
#     def __init__(self, limit: int = 0):
#         self.limit = limit
#         self.items = []

#     def append(self, experience: dict):
#         for k, v in experience.items():
#             if sinstance(v, torch.Tensor):
#                 experience[k] = [torch.unbind(v)]
#         for i in range(len(experience["texts"]))