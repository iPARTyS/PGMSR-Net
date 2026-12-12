from torch import nn


class EfficientContextAttention(nn.Module):

    def __init__(self, dim, heads):
        super().__init__()
        if dim < 1 or heads < 1 or dim % heads:
            raise ValueError("dim must be positive and divisible by heads")
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out_projection = nn.Linear(dim, dim)

    def forward(self, x):
        if x.ndim != 3 or x.shape[-1] != self.dim:
            raise ValueError(f"Expected [batch_times_time, electrodes, {self.dim}]")
        batch_time, electrodes, _ = x.shape
        qkv = self.qkv(x).reshape(batch_time, electrodes, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q = q.softmax(dim=-1)
        k = k.softmax(dim=-2)
        context = k.transpose(-2, -1) @ v
        features = (
            (q @ context).transpose(1, 2).reshape(batch_time, electrodes, self.dim)
        )
        return self.out_projection(features)
