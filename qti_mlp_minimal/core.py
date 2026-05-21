import torch
from torch import nn


class QTIMLP(nn.Module):
    """Legacy QTI_MLP architecture with the original layer sizes."""

    def __init__(self, n_scans, n_invars, layer_norm=False, final_sigmoid=False, bias=True):
        super().__init__()
        layers = []
        if layer_norm:
            layers.append(nn.LayerNorm(n_scans, elementwise_affine=False))
        layers.extend([
            nn.Linear(n_scans, 128, bias=bias),
            nn.ReLU(),
            nn.Linear(128, 256, bias=bias),
            nn.ReLU(),
            nn.Linear(256, 128, bias=bias),
            nn.ReLU(),
            nn.Linear(128, 32, bias=bias),
            nn.ReLU(),
            nn.Linear(32, n_invars, bias=bias),
        ])
        if final_sigmoid:
            layers.append(nn.Sigmoid())
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)
