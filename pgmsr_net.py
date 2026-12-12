import torch
from torch import nn
from torch.nn import functional as F
from .efficient_context_attention import EfficientContextAttention
from .wavelet_time_frequency_attention import WaveletTimeFrequencyAttention
from .temporal_backbone import TemporalEncoder, TemporalDecoder
from .multiscale_temporal import ProgressiveMultiScaleTemporalBlock


class ElectrodeDependencyTransformer(nn.Module):

    def __init__(self, dim, heads, ffn_dim, dropout, *, use_efficient_context=False):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, dim),
            nn.Dropout(dropout),
        )
        self.dropout = nn.Dropout(dropout)
        self.efficient_context = (
            EfficientContextAttention(dim, heads) if use_efficient_context else None
        )
        if use_efficient_context:
            self.context_gate = nn.Parameter(torch.zeros(()))

    def forward(self, x, attention_bias=None):
        normalized = self.norm1(x)
        y = self.attention(
            normalized,
            normalized,
            normalized,
            attn_mask=attention_bias,
            need_weights=False,
        )[0]
        if self.efficient_context is not None:
            y = y + torch.tanh(self.context_gate) * self.efficient_context(normalized)
        x = x + self.dropout(y)
        return x + self.ffn(self.norm2(x))


class HierarchicalSourceCrossAttention(nn.Module):

    def __init__(self, dim, heads, ffn_dim, dropout):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(
            dim, heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, dim),
            nn.Dropout(dropout),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, query, memory, attention_bias=None):
        kv = self.norm_kv(memory)
        y = self.attention(
            self.norm_q(query), kv, kv, attn_mask=attention_bias, need_weights=False
        )[0]
        x = query + self.dropout(y)
        return x + self.ffn(self.norm2(x))


class PGMSRNet(nn.Module):

    def __init__(
        self,
        n_channels=64,
        n_times=256,
        n_sources=1024,
        *,
        hierarchy,
        inverse_filter=None,
        use_eloreta=True,
        dim=64,
        heads=4,
        ffn_dim=128,
        dropout=0.05,
        use_haar=False,
        use_efficient_context=False,
        normalized_gain,
        without_physics="none",
    ):
        super().__init__()
        if n_channels != 64 or n_sources != 1024 or n_times < 8 or n_times % 8:
            raise ValueError(
                "Requires 64 channels, 1024 sources, and time divisible by 8"
            )
        if (
            dim < 1
            or heads < 1
            or dim % heads
            or (ffn_dim < 1)
            or (not 0 <= dropout < 1)
        ):
            raise ValueError("Invalid Transformer configuration")
        self.n_channels = n_channels
        self.n_times = n_times
        self.n_sources = n_sources
        self.dim = dim
        self.use_eloreta = bool(use_eloreta)
        for name, count, upper in [
            ("parent1024to256", 1024, 256),
            ("parent256to64", 256, 64),
        ]:
            v = torch.as_tensor(hierarchy[name], dtype=torch.long).detach().clone()
            if tuple(v.shape) != (count,) or not torch.equal(
                torch.unique(v), torch.arange(upper)
            ):
                raise ValueError("Invalid nonempty hierarchy parent mapping: " + name)
            self.register_buffer(name, v)
        for name, shape in [
            ("xyz64", (64, 3)),
            ("xyz256", (256, 3)),
            ("xyz1024", (1024, 3)),
            ("area1024", (1024,)),
            ("area256", (256,)),
        ]:
            v = torch.as_tensor(hierarchy[name], dtype=torch.float32).detach().clone()
            if (
                tuple(v.shape) != shape
                or not torch.isfinite(v).all()
                or (name.startswith("area") and torch.any(v <= 0))
            ):
                raise ValueError("Invalid hierarchy array: " + name)
            self.register_buffer(name, v)
        if self.use_eloreta:
            if inverse_filter is None:
                raise ValueError("eLORETA filter required")
            inv = torch.as_tensor(inverse_filter, dtype=torch.float32).detach().clone()
            if (
                tuple(inv.shape) != (n_sources, n_channels)
                or not torch.isfinite(inv).all()
            ):
                raise ValueError("inverse filter must be finite [1024,64]")
            self.register_buffer("eloreta_filter", inv)
        self.temporal_encoder = TemporalEncoder()
        self.temporal_encoder_multiscale = ProgressiveMultiScaleTemporalBlock(32)
        self.electrode_input = nn.Linear(32, dim)
        self.electrode_position = nn.Parameter(torch.zeros(1, 1, n_channels, dim))
        nn.init.trunc_normal_(self.electrode_position, std=0.02)
        self.electrode_transformer = ElectrodeDependencyTransformer(
            dim, heads, ffn_dim, dropout, use_efficient_context=use_efficient_context
        )
        self.position_mlps = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(3, dim), nn.GELU(), nn.Linear(dim, dim))
                for _ in range(3)
            ]
        )
        if self.use_eloreta:
            self.prior_projections = nn.ModuleList(
                [nn.Linear(1, dim, bias=False) for _ in range(3)]
            )
            for layer in self.prior_projections:
                nn.init.zeros_(layer.weight)
        self.source_decoders = nn.ModuleList(
            [
                HierarchicalSourceCrossAttention(dim, heads, ffn_dim, dropout)
                for _ in range(3)
            ]
        )
        self.source_projection = nn.Conv2d(dim, 48, 1)
        self.temporal_decoder_multiscale = ProgressiveMultiScaleTemporalBlock(48)
        self.temporal_decoder = TemporalDecoder()
        self.wavelet_electrode_fusion = (
            WaveletTimeFrequencyAttention() if use_haar else None
        )
        if without_physics not in (
            "none",
            "gram",
            "adjoint",
            "sensitivity",
            "pcrr",
            "all",
        ):
            raise ValueError(f"Unknown physics ablation: {without_physics}")
        self.without_physics = without_physics
        gain = torch.as_tensor(normalized_gain, dtype=torch.float32).detach().clone()
        if (
            gain.shape != (n_channels, n_sources)
            or not torch.isfinite(gain).all()
            or (not gain.any())
        ):
            raise ValueError(
                "Expected a finite, nonzero normalized template gain [64,1024]"
            )
        self.register_buffer("template_gain", gain)
        for name, parent, area, count in [
            ("fine_pool", self.parent1024to256, self.area1024, 256),
            ("mid_pool", self.parent256to64, self.area256, 64),
        ]:
            membership = (
                F.one_hot(parent, num_classes=count).to(area.dtype) * area[:, None]
            )
            self.register_buffer(
                name, membership / membership.sum(dim=0), persistent=False
            )
        if self._enabled("gram"):
            self.gram_weight = nn.Parameter(torch.tensor(0.1))
        if self._enabled("sensitivity"):
            self.sensitivity_weight = nn.Parameter(torch.tensor(0.1))
        if self._enabled("adjoint"):
            self.adjoint_projections = nn.ModuleList(
                [nn.Linear(dim, dim, bias=False) for _ in range(3)]
            )
        if self._enabled("pcrr"):
            self.step_size = nn.Parameter(torch.tensor(0.1))
            self.calibration = nn.Conv1d(
                n_sources, n_sources, 1, groups=n_sources, bias=False
            )
            nn.init.ones_(self.calibration.weight)

    def _enabled(self, component):
        return self.without_physics not in (component, "all")

    def gain_pyramid(self, gain):
        mid = gain @ self.fine_pool
        coarse = mid @ self.mid_pool
        return (coarse, mid, gain)

    @staticmethod
    def _pool(values, parent, area, n_parent):
        numerator = values.new_zeros(*values.shape[:2], n_parent)
        numerator.index_add_(2, parent, values * area)
        denominator = area.new_zeros(n_parent)
        denominator.index_add_(0, parent, area)
        return numerator / denominator

    def _cross(self, level, query, memory, attention_bias=None):
        b, t, n, d = query.shape
        out = self.source_decoders[level](
            query.reshape(b * t, n, d),
            memory.reshape(b * t, memory.shape[2], d),
            attention_bias,
        )
        return out.reshape(b, t, n, d)

    def forward(self, x, lead_field=None, *, return_initial=False):
        if x.ndim != 3 or tuple(x.shape[1:]) != (self.n_channels, self.n_times):
            raise ValueError(f"Expected [B,{self.n_channels},{self.n_times}]")
        b = x.shape[0]
        t = self.n_times // 8
        gain = self.template_gain if lead_field is None else lead_field
        if (
            gain.shape != (self.n_channels, self.n_sources)
            or gain.device != x.device
            or gain.dtype != x.dtype
        ):
            raise ValueError(
                "Pass one [64,1024] normalized gain matching the EEG device and dtype"
            )
        if lead_field is not None and (
            not torch.isfinite(gain).all() or not gain.any()
        ):
            raise ValueError("Subject lead field is nonfinite or zero")
        gains = (
            self.gain_pyramid(gain)
            if self._enabled("adjoint") or self._enabled("sensitivity")
            else None
        )
        gram_bias = sensitivity_bias = None
        if self._enabled("gram"):
            gram = F.normalize(gain @ gain.T, dim=1)
            gram_bias = self.gram_weight * (gram.abs() + 1e-06).log()
        if self._enabled("sensitivity"):
            coarse = F.normalize(gains[0], dim=0)
            sensitivity_bias = self.sensitivity_weight * (coarse.T.abs() + 1e-06).log()
        features = self.temporal_encoder_multiscale(
            self.temporal_encoder(x.unsqueeze(1))
        )
        if self.wavelet_electrode_fusion is not None:
            features = self.wavelet_electrode_fusion(x, features)
        e = self.electrode_input(features.permute(0, 3, 2, 1)) + self.electrode_position
        e = self.electrode_transformer(
            e.reshape(b * t, self.n_channels, self.dim), gram_bias
        ).reshape(b, t, self.n_channels, self.dim)
        if self.use_eloreta:
            signal = F.avg_pool1d(x, 8, 8)
            p1024 = torch.matmul(self.eloreta_filter, signal).transpose(1, 2)
            p256 = self._pool(p1024, self.parent1024to256, self.area1024, 256)
            p64 = self._pool(p256, self.parent256to64, self.area256, 64)
            priors = (p64, p256, p1024)
        else:
            priors = (None, None, None)
        positions = (self.xyz64, self.xyz256, self.xyz1024)
        f = None
        for i in range(3):
            pos = self.position_mlps[i](positions[i] / 0.1).view(1, 1, -1, self.dim)
            if i == 0:
                q = pos.expand(b, t, -1, -1)
                memory = e
            else:
                parent = self.parent256to64 if i == 1 else self.parent1024to256
                q = f.index_select(2, parent) + pos
                memory = f
            if priors[i] is not None:
                q = q + self.prior_projections[i](priors[i].unsqueeze(-1))
            if self._enabled("adjoint"):
                q = q + self.adjoint_projections[i](gains[i].T @ e)
            f = self._cross(i, q, memory, sensitivity_bias if i == 0 else None)
        f = self.source_projection(f.permute(0, 3, 2, 1).contiguous())
        f = self.temporal_decoder_multiscale(f)
        initial = self.temporal_decoder(f).squeeze(1)
        estimate = initial
        if self._enabled("pcrr"):
            residual = x - gain @ initial
            estimate = initial + self.step_size * self.calibration(gain.T @ residual)
        return (estimate, initial) if return_initial else estimate

    def regularization_loss(self, l1=0.001, l2=0.001):
        loss = next(self.parameters()).new_zeros(())
        for layer in self.modules():
            if isinstance(layer, (nn.Conv1d, nn.Conv2d, nn.ConvTranspose2d)):
                loss = (
                    loss
                    + l1 * layer.weight.abs().sum()
                    + l2 * layer.weight.square().sum()
                )
                if layer.bias is not None:
                    loss = loss + l2 * layer.bias.square().sum()
        return loss
