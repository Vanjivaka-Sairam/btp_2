import torch
import torch.nn as nn
import torch.nn.functional as F


# sobel-based edge loss for sharpness
class GradientLoss(nn.Module):
    def __init__(self):
        super().__init__()
        kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32)
        ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],  dtype=torch.float32)
        self.register_buffer('kx', kx.view(1, 1, 3, 3))
        self.register_buffer('ky', ky.view(1, 1, 3, 3))

    def _grad(self, img: torch.Tensor) -> torch.Tensor:
        B, C, H, W = img.shape
        img_flat = img.reshape(B * C, 1, H, W)
        gx = F.conv2d(img_flat, self.kx, padding=1)
        gy = F.conv2d(img_flat, self.ky, padding=1)
        return torch.sqrt(gx ** 2 + gy ** 2 + 1e-8).reshape(B, C, H, W)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(self._grad(pred), self._grad(target))


# lpips perceptual loss with fallback if not installed
class PerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        try:
            import lpips
            self.fn      = lpips.LPIPS(net='vgg')
            self.enabled = True
        except ImportError:
            print("[DarkHazeIRLoss] lpips not found — perceptual loss disabled.")
            self.fn      = None
            self.enabled = False

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return torch.tensor(0.0, device=pred.device)
        # lpips expects [-1, 1]
        pred_n   = pred   * 2.0 - 1.0
        target_n = target * 2.0 - 1.0
        return self.fn(pred_n, target_n).mean()


# combined loss: l1 + lpips + edge + lol guidance + haze weight
class DarkHazeIRLoss(nn.Module):
    def __init__(
        self,
        lambda_pixel:  float = 1.0,
        lambda_percep: float = 0.1,
        lambda_edge:   float = 0.05,
        lambda_lol:    float = 0.5,
        lambda_haze:   float = 1.0,
    ):
        super().__init__()
        self.lambda_pixel  = lambda_pixel
        self.lambda_percep = lambda_percep
        self.lambda_edge   = lambda_edge
        self.lambda_lol    = lambda_lol
        self.lambda_haze   = lambda_haze

        self.l1     = nn.L1Loss()
        self.grad   = GradientLoss()
        self.percep = PerceptualLoss()

    def forward(
        self,
        pred:      torch.Tensor,
        target:    torch.Tensor,
        x_lol:     torch.Tensor | None = None,
        haze_mask: torch.Tensor | None = None,
    ) -> dict:
        losses = {}

        losses['pixel']  = self.lambda_pixel  * self.l1(pred, target)
        losses['percep'] = self.lambda_percep * self.percep(pred, target)
        losses['edge']   = self.lambda_edge   * self.grad(pred, target)

        # encoder guidance: upsample bottleneck estimate and compare to gt
        if x_lol is not None:
            lol_up = F.interpolate(x_lol, size=target.shape[-2:],
                                   mode='bilinear', align_corners=False)
            losses['lol'] = self.lambda_lol * (self.l1(lol_up, target) + self.percep(lol_up, target))
        else:
            losses['lol'] = torch.tensor(0.0, device=pred.device)

        # extra penalty on haze samples
        if haze_mask is not None and haze_mask.any():
            losses['haze'] = self.lambda_haze * self.l1(pred[haze_mask], target[haze_mask])
        else:
            losses['haze'] = torch.tensor(0.0, device=pred.device)

        losses['total'] = sum(losses.values())
        return losses
