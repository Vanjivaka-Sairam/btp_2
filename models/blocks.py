import torch
import torch.nn as nn
import torch.nn.functional as F


# channel attention: squeeze-and-excite without nonlinearity
class SCA(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc   = nn.Conv2d(channels, channels, 1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(self.pool(x))


# gating: split channels, use one half to gate the other
class SimpleGate(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


# layernorm adapted for (b, c, h, w) tensors
class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


# spatial attention: depthwise conv + sca + gate
class SpAM(nn.Module):
    def __init__(self, channels: int, dw_expand: int = 2):
        super().__init__()
        mid = channels * dw_expand
        self.pw_in  = nn.Conv2d(channels, mid, 1)
        self.dw     = nn.Conv2d(mid, mid, 3, padding=1, groups=mid)
        self.pw_out = nn.Conv2d(mid, channels * 2, 1)  # 2x for gate split
        self.sca    = SCA(channels)
        self.sg     = SimpleGate()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pw_in(x)
        h = self.dw(h)
        h = self.pw_out(h)
        h1, h2 = h.chunk(2, dim=1)
        h1 = self.sca(h1)
        return self.sg(torch.cat([h1, h2], dim=1))


# frequency mlp: enhances fourier amplitude, leaves phase unchanged
class FreMLP(nn.Module):
    def __init__(self, channels: int, expand: int = 2):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, channels * expand, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels * expand, channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, H, W = x.shape
        x_fft   = torch.fft.rfft2(x, norm='ortho')
        amp     = torch.abs(x_fft)
        phase   = torch.angle(x_fft)
        amp_enh = self.mlp(amp)
        x_fft_enh = torch.polar(amp_enh, phase)
        return torch.fft.irfft2(x_fft_enh, s=(H, W), norm='ortho')


# encoder block: spatial attention + frequency mlp, both residual
class EBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.norm1  = LayerNorm2d(channels)
        self.spam   = SpAM(channels)
        self.norm2  = LayerNorm2d(channels)
        self.fremlp = FreMLP(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.spam(self.norm1(x))
        x = x + self.fremlp(self.norm2(x))
        return x


# dilated spatial attention: three parallel dilated convs for large receptive field
class DiSpAM(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.pw_in  = nn.Conv2d(channels, channels * 2, 1)
        self.dw1    = nn.Conv2d(channels, channels, 3, padding=1, dilation=1, groups=channels)
        self.dw4    = nn.Conv2d(channels, channels, 3, padding=4, dilation=4, groups=channels)
        self.dw9    = nn.Conv2d(channels, channels, 3, padding=9, dilation=9, groups=channels)
        self.merge  = nn.Conv2d(channels, channels, 3, padding=1)
        self.sca    = SCA(channels)
        self.pw_out = nn.Conv2d(channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        proj = self.pw_in(x)
        gate, content = proj.chunk(2, dim=1)
        combined = self.dw1(content) * self.dw4(content) * self.dw9(content)
        combined = self.sca(self.merge(combined))
        return self.pw_out(combined * gate)


# gated feed-forward: pointwise convs with simple gate activation
class GatedFFN(nn.Module):
    def __init__(self, channels: int, expand: int = 2):
        super().__init__()
        self.pw1 = nn.Conv2d(channels, channels * expand * 2, 1)
        self.sg  = SimpleGate()
        self.pw2 = nn.Conv2d(channels * expand, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw2(self.sg(self.pw1(x)))


# decoder block: dilated spatial attention + gated ffn, both residual
class DBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.norm1  = LayerNorm2d(channels)
        self.dispam = DiSpAM(channels)
        self.norm2  = LayerNorm2d(channels)
        self.gffn   = GatedFFN(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.dispam(self.norm1(x))
        x = x + self.gffn(self.norm2(x))
        return x
