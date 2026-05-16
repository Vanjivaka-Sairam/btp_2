from dataclasses import dataclass, field
from typing import List


@dataclass
class ModelConfig:
    base_channels:  int       = 32                                      # feature width (32=small, 64=large)
    num_eblocks:    List[int] = field(default_factory=lambda: [2, 2, 4])
    num_dblocks:    List[int] = field(default_factory=lambda: [2, 2, 4])
    attn_num_heads: int       = 8
    attn_num_layers:int       = 2
    attn_dropout:   float     = 0.0
    in_channels:    int       = 3
    out_channels:   int       = 3


@dataclass
class TrainConfig:
    # dataset paths
    lolv1_train:      str = "data/LOLv1/train"
    lolv1_val:        str = "data/LOLv1/val"
    lolblur_train:    str = "data/LOLBlur/train"
    lolv2_real_train: str = "data/LOLv2/Real/train"
    lolv2_syn_train:  str = "data/LOLv2/Synthetic/train"
    lsrw_train:       str = "data/LSRW/train"
    haze_train:       str = "data/8KDehaze/train"
    ohaze_train:      str = "data/O-HAZE/train"
    ohaze_val:        str = "data/O-HAZE/val"

    # training settings
    patch_size:    int   = 256
    batch_size:    int   = 4
    num_workers:   int   = 2
    num_epochs:    int   = 300
    learning_rate: float = 2e-4
    weight_decay:  float = 1e-4
    lr_min:        float = 1e-6

    # loss weights
    lambda_pixel:  float = 1.0
    lambda_percep: float = 0.1
    lambda_edge:   float = 0.05   # keep low — high values cause psnr collapse
    lambda_lol:    float = 0.5
    lambda_haze:   float = 1.0

    # checkpointing
    save_dir:   str = "checkpoints"
    log_dir:    str = "logs"
    save_every: int = 10
    resume:     str = ""


@dataclass
class InferenceConfig:
    checkpoint:    str   = "checkpoints/best.pth"
    input_path:    str   = ""
    output_dir:    str   = "results"
    patch_size:    int   = 512
    patch_overlap: int   = 64
    device:        str   = "cuda"
