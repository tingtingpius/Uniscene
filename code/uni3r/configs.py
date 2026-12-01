from dataclasses import dataclass

@dataclass
class DUSt3RConfig:
    pretrained_model_name_or_path: str
    # ... other dust3r specific configs

@dataclass
class PointTransformerConfig:
    enc_depths: list[int]
    enc_channels: list[int]
    enc_num_head: list[int]
    enc_patch_size: list[int]
    dec_depths: list[int]
    dec_channels: list[int]
    dec_num_head: list[int]
    dec_patch_size: list[int]
    # ... other point transformer specific configs

@dataclass
class GaussianHeadConfig:
    rgb_residual: bool
    d_gs_feats: int = 64
    # ... other gaussian head specific configs

@dataclass
class LSegConfig:
    pretrained_model_name_or_path: str
    half_res: bool
    device: str = 'cuda'
    # ... other lseg specific configs

@dataclass
class WanConfig:
    """Configuration for Wan loading, flow matching, and LoRA adaptation.

    All fields are YAML-literal-safe (no torch objects).
    """
    model_size: str = "14B"                                     # "1.3B" | "14B"
    ckpt_dir_1_3b: str = "checkpoints/wan/Wan2.1-T2V-1.3B"
    ckpt_dir_14b: str = "checkpoints/wan/Wan2.1-T2V-14B"
    vae_ckpt: str = "checkpoints/wan/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth"
    t5_ckpt: str = "checkpoints/wan/Wan2.1-T2V-1.3B/models_t5_umt5-xxl-enc-bf16.pth"
    t5_tokenizer: str = "checkpoints/wan/Wan2.1-T2V-1.3B/google/umt5-xxl"
    latent_c: int = 16                                          # native Wan VAE/DiT channels
    latent_grid_g: int = 32                                     # each A/G/S tile
    wan_latent_grid: int = 32                                   # Wan-VAE latent grid @ 256x256 (/8)
    num_views: int = 4                                          # S views -> Wan temporal length
    text_len: int = 512
    lora_rank: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.0
    use_flash_attn: bool = True
    dtype: str = "bfloat16"
    skip_t5: bool = False                                   # smoke-only: dummy text cond (DiT-core validate)

@dataclass
class LSMConfig:
    dust3r_config: DUSt3RConfig
    point_transformer_config: PointTransformerConfig
    gaussian_head_config: GaussianHeadConfig
    lseg_config: LSegConfig
    freeze_dust3r: bool = True
    freeze_lseg: bool = True
    wan_config: WanConfig = None                                 # None keeps existing runs/tests working
