import math
import torch
from torch import nn
from torch.nn import functional as F


class WaveletTimeFrequencyAttention(nn.Module):

    def __init__(self, channels=32, heads=4):
        super().__init__()
        self.project = nn.Sequential(
            nn.Conv2d(2, channels, 1, bias=False), nn.BatchNorm2d(channels), nn.GELU()
        )
        self.query_norm = nn.LayerNorm(channels)
        self.wave_norm = nn.LayerNorm(channels)
        self.attention = nn.MultiheadAttention(channels, heads, batch_first=True)
        self.out_norm = nn.LayerNorm(channels)
        self.gate = nn.Parameter(torch.tensor(0.1))

    def forward(self, eeg, temporal):
        if eeg.ndim != 3 or temporal.ndim != 4:
            raise ValueError("expected EEG [B,E,T] and features [B,C,E,Tf]")
        if eeg.shape[0] != temporal.shape[0] or eeg.shape[1] != temporal.shape[2]:
            raise ValueError("EEG and temporal feature electrode dimensions must match")
        if eeg.shape[-1] % 2:
            raise ValueError("Haar transform requires an even temporal length")
        even, odd = (eeg[..., 0::2], eeg[..., 1::2])
        low = (even + odd) / math.sqrt(2.0)
        high = (even - odd) / math.sqrt(2.0)
        wave = self.project(torch.stack((low, high), dim=1))
        wave = F.adaptive_avg_pool2d(wave, (eeg.shape[1], temporal.shape[-1]))
        batch, channels, electrodes, times = temporal.shape
        query = temporal.permute(0, 3, 2, 1).reshape(
            batch * times, electrodes, channels
        )
        wave = wave.permute(0, 3, 2, 1).reshape(batch * times, electrodes, channels)
        memory = self.wave_norm(wave)
        attended, _ = self.attention(
            self.query_norm(query), memory, memory, need_weights=False
        )
        fused = query + torch.tanh(self.gate) * self.out_norm(attended)
        return (
            fused.reshape(batch, times, electrodes, channels)
            .permute(0, 3, 2, 1)
            .contiguous()
        )
