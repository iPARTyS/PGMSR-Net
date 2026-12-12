import torch
from torch import nn
from .temporal_backbone import PGMSRBackbone


class ProgressiveMultiScaleTemporalBlock(nn.Module):

    def __init__(self, channels, kernel_sizes=(3, 5, 9), expansion_factor=2):
        super().__init__()
        if channels < 1 or expansion_factor < 1:
            raise ValueError("channels and expansion_factor must be positive")
        if not kernel_sizes or any((k < 1 or k % 2 == 0 for k in kernel_sizes)):
            raise ValueError("kernel_sizes must contain positive odd integers")
        expanded = channels * expansion_factor
        self.expand = nn.Sequential(
            nn.Conv2d(channels, expanded, 1, bias=False),
            nn.BatchNorm2d(expanded, eps=0.001, momentum=0.01),
            nn.ELU(),
        )
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(
                        expanded,
                        expanded,
                        (1, k),
                        padding=(0, k // 2),
                        groups=expanded,
                        bias=False,
                    ),
                    nn.BatchNorm2d(expanded, eps=0.001, momentum=0.01),
                    nn.ELU(),
                )
                for k in kernel_sizes
            ]
        )
        self.project = nn.Sequential(
            nn.Conv2d(expanded, channels, 1, bias=False),
            nn.BatchNorm2d(channels, eps=0.001, momentum=0.01),
        )

    def forward(self, x):
        features = self.expand(x)
        combined = torch.stack([branch(features) for branch in self.branches]).mean(
            dim=0
        )
        return x + self.project(combined)


class PGMSRMultiScaleBackbone(PGMSRBackbone):

    def __init__(
        self,
        n_channels,
        n_times=40,
        n_sources=1024,
        kernel_sizes=(3, 5, 9),
        expansion_factor=2,
    ):
        super().__init__(n_channels, n_times, n_sources)
        self.temporal_encoder_multiscale = ProgressiveMultiScaleTemporalBlock(
            32, kernel_sizes, expansion_factor
        )
        self.temporal_decoder_multiscale = ProgressiveMultiScaleTemporalBlock(
            48, kernel_sizes, expansion_factor
        )

    def forward(self, x):
        if x.ndim != 3 or tuple(x.shape[1:]) != (self.n_channels, self.n_times):
            raise ValueError(
                f"Expected [batch,{self.n_channels},{self.n_times}], got {tuple(x.shape)}"
            )
        x = self.temporal_encoder(x.unsqueeze(1))
        x = self.temporal_encoder_multiscale(x)
        x = self.spatial_encoder(x)
        x = self.spatial_decoder(x)
        x = self.temporal_decoder_multiscale(x)
        return self.temporal_decoder(x).squeeze(1)
