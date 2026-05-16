import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

from .blocks import EBlock, DBlock, LayerNorm2d
from .global_attention import GlobalAttentionModule


# stride-2 conv: c -> 2c
class Downsampling(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


# pixel-shuffle upsampling: 2c -> c
class Upsampling(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch * 4, kernel_size=1)
        self.ps   = nn.PixelShuffle(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ps(self.conv(x))


def make_layer(block_cls, channels: int, num_blocks: int) -> nn.Sequential:
    return nn.Sequential(*[block_cls(channels) for _ in range(num_blocks)])


class DarkHazeIR(nn.Module):
    def __init__(
        self,
        base_channels: int = 32,
        num_eblocks: List[int] = [2, 2, 4],
        num_dblocks: List[int] = [2, 2, 4],
        attn_num_heads: int = 8,
        attn_num_layers: int = 2,
        attn_dropout: float = 0.0,
        in_channels: int = 3,
        out_channels: int = 3,
    ):
        super().__init__()
        C = base_channels

        # input projection
        self.inp_proj = nn.Conv2d(in_channels, C, kernel_size=3, padding=1)

        # encoder: 3 levels with downsampling
        self.enc1  = make_layer(EBlock, C,     num_eblocks[0])
        self.down1 = Downsampling(C, C * 2)
        self.enc2  = make_layer(EBlock, C * 2, num_eblocks[1])
        self.down2 = Downsampling(C * 2, C * 4)
        self.enc3  = make_layer(EBlock, C * 4, num_eblocks[2])

        # auxiliary low-light estimate for lol loss
        self.lol_head = nn.Conv2d(C * 4, out_channels, kernel_size=3, padding=1)

        # global attention bottleneck
        self.global_attn = GlobalAttentionModule(
            channels   = C * 4,
            num_heads  = attn_num_heads,
            num_layers = attn_num_layers,
            dropout    = attn_dropout,
        )

        # decoder: 3 levels with skip connections and upsampling
        self.up3    = Upsampling(C * 4, C * 2)
        self.merge2 = nn.Conv2d(C * 2 + C * 2, C * 2, kernel_size=1)
        self.dec3   = make_layer(DBlock, C * 2, num_dblocks[2])

        self.up2    = Upsampling(C * 2, C)
        self.merge1 = nn.Conv2d(C + C, C, kernel_size=1)
        self.dec2   = make_layer(DBlock, C, num_dblocks[1])

        self.dec1   = make_layer(DBlock, C, num_dblocks[0])

        # output projection
        self.out_proj = nn.Conv2d(C, out_channels, kernel_size=3, padding=1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # zero-init output heads so model starts as identity (better initial psnr)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        nn.init.zeros_(self.lol_head.weight)
        nn.init.zeros_(self.lol_head.bias)

    def forward(self, x: torch.Tensor):
        inp = x

        x  = self.inp_proj(x)

        e1 = self.enc1(x)
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))

        x_lol = self.lol_head(e3)

        g = self.global_attn(e3)

        d3 = self.up3(g)
        # align to skip connection in case of odd spatial sizes
        if d3.shape[2:] != e2.shape[2:]:
            d3 = F.interpolate(d3, size=e2.shape[2:], mode='bilinear', align_corners=False)
        d3 = self.dec3(self.merge2(torch.cat([d3, e2], dim=1)))

        d2 = self.up2(d3)
        if d2.shape[2:] != e1.shape[2:]:
            d2 = F.interpolate(d2, size=e1.shape[2:], mode='bilinear', align_corners=False)
        d2 = self.dec2(self.merge1(torch.cat([d2, e1], dim=1)))

        d1 = self.dec1(d2)

        out = self.out_proj(d1)
        # align output to input size before global residual
        if out.shape[2:] != inp.shape[2:]:
            out = F.interpolate(out, size=inp.shape[2:], mode='bilinear', align_corners=False)
        out = out + inp

        return out, x_lol

    @torch.no_grad()
    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def build_darkhazeir(config) -> DarkHazeIR:
    return DarkHazeIR(
        base_channels   = config.base_channels,
        num_eblocks     = config.num_eblocks,
        num_dblocks     = config.num_dblocks,
        attn_num_heads  = config.attn_num_heads,
        attn_num_layers = config.attn_num_layers,
        attn_dropout    = config.attn_dropout,
        in_channels     = config.in_channels,
        out_channels    = config.out_channels,
    )
