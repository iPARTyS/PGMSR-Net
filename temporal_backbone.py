import math
import torch
from torch import nn
from torch.nn import functional as F


class ConvBlock(nn.Module):

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel,
        stride=(1, 1),
        transpose=False,
        valid=False,
        activation=True,
        bias=True,
    ):
        super().__init__()
        self.kernel, self.stride = (kernel, stride)
        self.transpose, self.valid = (transpose, valid)
        layer = nn.ConvTranspose2d if transpose else nn.Conv2d
        self.conv = layer(in_channels, out_channels, kernel, stride=stride, bias=bias)
        self.bn = nn.BatchNorm2d(out_channels, eps=0.001, momentum=0.01)
        self.act = nn.ELU() if activation else nn.Identity()
        nn.init.xavier_uniform_(self.conv.weight)
        if self.conv.bias is not None:
            nn.init.zeros_(self.conv.bias)

    def forward(self, x):
        if not self.valid and (not self.transpose):
            pad = []
            for size, kernel, stride in zip(
                reversed(x.shape[-2:]), reversed(self.kernel), reversed(self.stride)
            ):
                total = max((math.ceil(size / stride) - 1) * stride + kernel - size, 0)
                pad.extend((total // 2, total - total // 2))
            x = F.pad(x, pad)
        x = self.conv(x)
        if self.transpose and (not self.valid):
            h_crop = self.kernel[0] - self.stride[0]
            w_crop = self.kernel[1] - self.stride[1]
            if h_crop < 0 or w_crop < 0:
                raise ValueError("unsupported transposed-convolution SAME geometry")
            x = x[
                ...,
                h_crop // 2 : x.shape[-2] - (h_crop - h_crop // 2),
                w_crop // 2 : x.shape[-1] - (w_crop - w_crop // 2),
            ]
        return self.act(self.bn(x))


class TemporalEncoder(nn.Module):

    def __init__(self):
        super().__init__()
        layers, channels = ([], 1)
        for width in (8, 16, 32):
            layers.extend(
                (
                    ConvBlock(channels, width, (1, 5), (1, 2)),
                    ConvBlock(width, width, (1, 5)),
                )
            )
            channels = width
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class SpatialEncoder(nn.Module):

    def __init__(self, n_channels):
        super().__init__()
        self.layer = ConvBlock(32, 64, (n_channels, 1), valid=True)

    def forward(self, x):
        return self.layer(x)


class SpatialDecoder(nn.Module):

    def __init__(self):
        super().__init__()
        layers, channels = ([], 64)
        for i, width in enumerate((64, 64, 64, 64, 48, 48, 48, 48, 48, 48)):
            layers.append(
                ConvBlock(
                    channels, width, (10, 1), (2, 1), transpose=True, activation=i != 9
                )
            )
            channels = width
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


class TemporalDecoder(nn.Module):

    def __init__(self):
        super().__init__()
        layers, channels = ([], 48)
        for up, refine in ((32, 28), (28, 24), (24, None)):
            layers.append(ConvBlock(channels, up, (1, 6), (1, 2), transpose=True))
            channels = up
            if refine is not None:
                layers.append(ConvBlock(channels, refine, (1, 6), transpose=True))
                channels = refine
        self.layers = nn.Sequential(*layers)
        self.source_projection = ConvBlock(
            channels, 1, (1, 6), transpose=True, activation=False, bias=False
        )

    def forward(self, x):
        return self.source_projection(self.layers(x))


class PGMSRBackbone(nn.Module):

    def __init__(self, n_channels, n_times=40, n_sources=1024):
        super().__init__()
        if n_channels < 1 or n_sources != 1024 or n_times < 8 or n_times % 8:
            raise ValueError(
                "Require positive channels, 1024 sources and time divisible by 8"
            )
        self.n_channels, self.n_times, self.n_sources = (n_channels, n_times, n_sources)
        self.temporal_encoder = TemporalEncoder()
        self.spatial_encoder = SpatialEncoder(n_channels)
        self.spatial_decoder = SpatialDecoder()
        self.temporal_decoder = TemporalDecoder()

    def forward(self, x):
        if x.ndim != 3 or tuple(x.shape[1:]) != (self.n_channels, self.n_times):
            raise ValueError(
                f"Expected [batch,{self.n_channels},{self.n_times}], got {tuple(x.shape)}"
            )
        x = x.unsqueeze(1)
        x = self.temporal_encoder(x)
        x = self.spatial_encoder(x)
        x = self.spatial_decoder(x)
        x = self.temporal_decoder(x)
        return x.squeeze(1)

    def regularization_loss(self, l1=0.001, l2=0.001):
        loss = next(self.parameters()).new_zeros(())
        for layer in self.modules():
            if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d)):
                loss = (
                    loss
                    + l1 * layer.weight.abs().sum()
                    + l2 * layer.weight.square().sum()
                )
                if layer.bias is not None:
                    loss = loss + l2 * layer.bias.square().sum()
        return loss
