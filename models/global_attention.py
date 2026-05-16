import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# rms normalization for transformer layers
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-8):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))
        self.eps   = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.norm(dim=-1, keepdim=True) * (x.shape[-1] ** -0.5)
        return (x / (rms + self.eps)) * self.scale


# split spatial grid into non-overlapping windows
def window_partition(x: torch.Tensor, window_size: int) -> torch.Tensor:
    B, H, W, C = x.shape
    x = x.view(B, H // window_size, window_size, W // window_size, window_size, C)
    windows = x.permute(0, 1, 3, 2, 4, 5).contiguous()
    windows = windows.view(-1, window_size, window_size, C)
    return windows


# merge windows back into feature map
def window_reverse(windows: torch.Tensor, window_size: int, H: int, W: int) -> torch.Tensor:
    B = int(windows.shape[0] / (H * W / window_size / window_size))
    x = windows.view(B, H // window_size, W // window_size, window_size, window_size, -1)
    x = x.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, H, W, -1)
    return x


# window multi-head self-attention with relative position bias
class WindowAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8,
                 window_size: int = 8, dropout: float = 0.0):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads   = num_heads
        self.head_dim    = dim // num_heads
        self.scale       = self.head_dim ** -0.5
        self.window_size = window_size

        self.qkv     = nn.Linear(dim, dim * 3, bias=False)
        self.proj    = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

        # relative position bias table and index
        self.rel_pos_bias_table = nn.Parameter(
            torch.zeros((2 * window_size - 1) ** 2, num_heads)
        )
        nn.init.trunc_normal_(self.rel_pos_bias_table, std=0.02)

        coords_h = torch.arange(window_size)
        coords_w = torch.arange(window_size)
        coords   = torch.stack(torch.meshgrid(coords_h, coords_w, indexing='ij'))
        coords_flat = coords.flatten(1)
        rel_coords = coords_flat[:, :, None] - coords_flat[:, None, :]
        rel_coords = rel_coords.permute(1, 2, 0).contiguous()
        rel_coords[:, :, 0] += window_size - 1
        rel_coords[:, :, 1] += window_size - 1
        rel_coords[:, :, 0] *= 2 * window_size - 1
        self.register_buffer('rel_pos_index', rel_coords.sum(-1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B_, N, C = x.shape
        qkv = self.qkv(x).reshape(B_, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        attn = (q @ k.transpose(-2, -1)) * self.scale

        # add relative position bias
        rel_bias = self.rel_pos_bias_table[self.rel_pos_index.view(-1)]
        rel_bias = rel_bias.view(N, N, self.num_heads).permute(2, 0, 1)
        attn = attn + rel_bias.unsqueeze(0)

        attn = self.dropout(attn.softmax(dim=-1))
        out = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        return self.proj(out)


# transformer block: window attention + ffn, both residual
class WindowTransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8,
                 window_size: int = 8, ffn_expand: int = 4,
                 dropout: float = 0.0):
        super().__init__()
        self.window_size = window_size
        self.norm1 = RMSNorm(dim)
        self.attn  = WindowAttention(dim, num_heads, window_size, dropout)
        self.norm2 = RMSNorm(dim)
        self.ffn   = nn.Sequential(
            nn.Linear(dim, dim * ffn_expand),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * ffn_expand, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, H, W, C = x.shape
        ws = self.window_size

        # pad to multiple of window_size
        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
        _, Hp, Wp, _ = x.shape

        shortcut = x
        x_norm   = self.norm1(x)
        windows  = window_partition(x_norm, ws)
        windows  = windows.view(-1, ws * ws, C)
        attn_out = self.attn(windows)
        attn_out = attn_out.view(-1, ws, ws, C)
        x        = shortcut + window_reverse(attn_out, ws, Hp, Wp)

        x = x + self.ffn(self.norm2(x))

        # remove padding
        if pad_h > 0 or pad_w > 0:
            x = x[:, :H, :W, :].contiguous()
        return x


# global attention module: wraps window transformer, converts conv layout to spatial and back
class GlobalAttentionModule(nn.Module):
    def __init__(self, channels: int, num_heads: int = 8,
                 num_layers: int = 2, dropout: float = 0.0,
                 window_size: int = 8):
        super().__init__()
        self.window_size = window_size
        self.layers = nn.ModuleList([
            WindowTransformerBlock(
                dim         = channels,
                num_heads   = num_heads,
                window_size = window_size,
                dropout     = dropout,
            )
            for _ in range(num_layers)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        x = x.permute(0, 2, 3, 1).contiguous()  # (b,c,h,w) -> (b,h,w,c)
        for layer in self.layers:
            x = layer(x)
        return x.permute(0, 3, 1, 2).contiguous()  # (b,h,w,c) -> (b,c,h,w)
