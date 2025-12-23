import math
import torch
from torch import nn

class RMSNorm(nn.Module):
    """
    Root-Mean-Square Layer Normalization.
    Normalizes to unit RMS over the last dimension, optionally with a learned weight.
    """
    def __init__(self, d: int, eps: float = 1e-6, elementwise_affine: bool = True):
        super().__init__()
        self.eps = eps
        self.elementwise_affine = elementwise_affine
        if elementwise_affine:
            self.weight = nn.Parameter(torch.ones(d))
        else:
            self.register_parameter('weight', None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (..., d)
        # compute RMS over last dim:
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        rms = torch.sqrt(variance + self.eps)
        x_normed = x / rms
        if self.elementwise_affine:
            # broadcast weight: shape (1,...,1,d)
            return x_normed * self.weight
        else:
            return x_normed