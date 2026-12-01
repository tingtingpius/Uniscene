"""Wan model loading, latent resampling, flow matching, and LoRA adaptation."""

import json
import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

from uni3r.configs import WanConfig

# The vendored Wan2.1 package lives under submodules/ and is wired into
# sys.path by the repo's path_manager (same mechanism as vggt/lang_seg/dust3r).
from uni3r.utils.path_manager import init_all_submodules

init_all_submodules()

from wan.modules.model import WanModel  # noqa: E402
from wan.modules.vae import WanVAE  # noqa: E402
from wan.modules.t5 import T5EncoderModel, umt5_xxl  # noqa: E402
from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler  # noqa: E402


# --------------------------------------------------------------------------- #
# G-latent <-> Wan-latent-grid mapping
# --------------------------------------------------------------------------- #
def resample_to_wan_grid(g: torch.Tensor, wan_grid: int = 32) -> torch.Tensor:
    """Map the unified latent ``(B, S, 16, 16, c_g)`` onto the Wan latent grid.

    Wan operates on video latents ``(B, C, F, H, W)``; the ``S`` views become
    the temporal axis (Gen3R's "views as a short video" trick). Spatial
    ``16x16 -> wan_grid`` via trilinear upsampling (Wan-VAE stride is 8x at
    256x256 -> 32x32 latent).
    """
    B, S, h, w, c = g.shape
    g = g.permute(0, 4, 1, 2, 3)  # (B, c_g, S, 16, 16)
    return F.interpolate(g, size=(S, wan_grid, wan_grid),
                         mode='trilinear', align_corners=False)


def resample_from_wan_grid(x: torch.Tensor, out_grid: int = 16) -> torch.Tensor:
    """Inverse of :func:`resample_to_wan_grid`.

    Maps the Wan-latent-grid sample ``(B, c_g, S, 32, 32)`` back to the unified
    latent ``(B, S, 16, 16, c_g)`` channel-last. ``sample`` returns this
    so the result is directly consumable by D_adp (GeometryDecoder).
    """
    B, C, S, H, W = x.shape
    x = F.interpolate(x, size=(S, out_grid, out_grid),
                      mode='trilinear', align_corners=False)
    return x.permute(0, 2, 3, 4, 1)  # (B, S, out_grid, out_grid, c_g)


# --------------------------------------------------------------------------- #
# Weight loaders
# --------------------------------------------------------------------------- #
def load_pretrained_wan(cfg: WanConfig, ckpt_dir: str,
                        load_weights: bool = True,
                        reinit_head: bool = None,
                        master_fp32: bool = False) -> WanModel:
    """Build the Wan DiT with adapted in/out channels and load the pretrained
    weights directly from the safetensors shard(s); see module docstring.

    Memory-aware (this is what lets the 14B fit host RAM under FSDP): only ONE
    model is ever alive (~28GB bf16 for the 14B) and the checkpoint shards are
    mmap'd via ``safe_open`` and copied param-by-param — no fp32 state-dict,
    no second full model. The previous from_pretrained+rebuild recipe peaked
    at ~2x (fp32 init + bf16 conversion + a full rebuild) and the OOM killer
    took down the 14B smoke once two FSDP ranks each loaded their own copy.

    ``load_weights=False`` skips the shard load and head re-init, for the
    FSDP ``sync_module_states`` recipe where only rank 0 materializes the real
    weights and the other ranks construct the same architecture on the meta
    device (call this under ``with torch.device('meta')``) — the constructor
    then costs ~0 RAM on the non-root ranks instead of ~28GB each.
    """
    with open(os.path.join(ckpt_dir, 'config.json')) as f:
        jc = json.load(f)
    is_i2v = jc.get('model_type', 't2v') == 'i2v'
    # I2V keeps the native 36-channel patch conv (noise16 + mask4 + condlatent16)
    # and native 16-channel output head; both load verbatim and must NOT be
    # re-adapted/reinitialised. T2V adapts in/out to cfg.latent_c as before.
    in_dim = 36 if is_i2v else cfg.latent_c
    out_dim = 16 if is_i2v else cfg.latent_c
    if reinit_head is None:
        reinit_head = False if is_i2v else (cfg.latent_c != jc.get('out_dim', 16))
    # qk_norm/cross_attn_norm/text_dim/window_size/patch_size are not
    # serialized (WanModel.ignore_for_config) -> use the constructor defaults.
    # master_fp32: build the FSDP-managed params in fp32 (uniform dtype within
    # each shard unit); MixedPrecision casts to bf16 only for forward compute,
    # and the optimizer keeps fp32 master weights (so small-LR LoRA/camera
    # updates are not quantised away). Otherwise build directly in bf16 (28GB).
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32 if master_fp32 else torch.bfloat16)
    try:
        # Build on the META device: avoids the ~double full-model random init
        # (per-Linear constructor kaiming, then init_weights() xavier over
        # every weight). On the fp32 14B that was ~10 min of single-threaded
        # CPU before the weights get overwritten from the checkpoint anyway.
        with torch.device('meta'):
            model = WanModel(
                model_type=jc.get('model_type', 't2v'),
                patch_size=(1, 2, 2),
                text_len=jc.get('text_len', 512),
                in_dim=in_dim,
                dim=jc['dim'], ffn_dim=jc['ffn_dim'], freq_dim=jc['freq_dim'],
                text_dim=4096,  # UMT5-XXL hidden size
                out_dim=out_dim,
                num_heads=jc['num_heads'], num_layers=jc['num_layers'],
                window_size=(-1, -1), qk_norm=True, cross_attn_norm=True,
                eps=jc.get('eps', 1e-6),
            )
    finally:
        torch.set_default_dtype(old_dtype)

    if not load_weights:
        return model

    # Materialize real, empty CPU params/buffers (recorded dtype) with no RNG.
    model.to_empty(device='cpu')

    # camera branch is now a standalone non-FSDP module on WanFlowMatching;
    # nothing to (re)init inside the FSDP-wrapped DiT here.
    model_params = dict(model.named_parameters())
    model_buffers = dict(model.named_buffers())
    shards = sorted(f for f in os.listdir(ckpt_dir)
                    if f.startswith('diffusion_pytorch_model')
                    and f.endswith('.safetensors'))
    assert shards, f'no diffusion_pytorch_model*.safetensors under {ckpt_dir}'
    missing = []
    for sf in shards:
        with safe_open(os.path.join(ckpt_dir, sf),
                       framework='pt', device='cpu') as fh:
            for name in fh.keys():
                t = fh.get_tensor(name)
                if name in model_params:
                    if model_params[name].shape == t.shape:
                        model_params[name].data.copy_(t)
                    # else: shape differs (channel-adaptive patchify/head)
                elif name in model_buffers:
                    model_buffers[name].data.copy_(t)
                else:
                    missing.append(name)
    # shape-mismatched keys = the channel-adaptive patchify/head (in_dim /
    # out_dim differ from the pretrained 16-channel model); that is expected.
    bad = [k for k in missing
           if not k.startswith(('patch_embedding.', 'head.'))]
    assert not bad, f"unexpected missing keys after Wan load: {bad}"

    # Drop the mmap'd shard page cache: the weights are already copied into the
    # bf16 model above, and leaving ~57GB of checkpoint file pages resident on
    # a shared 125GB box under load gets our process counted as ~38GB of
    # shmem-rss by the OOM killer. fadvise(DONTNEED) reclaims it immediately.
    for sf in shards:
        try:
            fd = os.open(os.path.join(ckpt_dir, sf), os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
        except OSError:
            pass

    # WanModel.init_weights() zero-initializes head.head.weight. That is a
    # good init for the *pretrained* output channel count, but with our
    # adapted out_dim the zero head also zeroes d(pred)/d(x_blocks), so no
    # gradient ever reaches the DiT blocks / LoRA. Fresh xavier init restores
    # a real forward/backward signal on the new output channels.
    #
    if reinit_head:
        nn.init.xavier_uniform_(model.head.head.weight)
        nn.init.zeros_(model.head.head.bias)
    return model


def load_wan_vae(cfg: WanConfig, device: str = 'cpu') -> WanVAE:
    """Load the Wan VAE in frozen evaluation mode."""
    vae = WanVAE(z_dim=16, vae_pth=cfg.vae_ckpt, dtype=torch.bfloat16,
                 device=device)  # internally eval + requires_grad_(False)
    return vae


def load_wan_t5(cfg: WanConfig) -> T5EncoderModel:
    """UMT5-XXL text encoder on CPU, built on meta to skip the CPU kaiming pass.

    The vendored constructor builds ~13B of Linears and runs kaiming init on
    CPU (single-threaded, minutes) purely to then overwrite them from the
    checkpoint. Build on meta -> materialize empty -> copy the checkpoint, and
    assemble the thin ``T5EncoderModel`` wrapper ourselves.
    """
    from wan.modules.tokenizers import HuggingfaceTokenizer
    tokenizer_path = cfg.t5_tokenizer
    # Allow a local tokenizer dir (bundled in the HF repo under google/umt5-xxl)
    # with a remote-id fallback.
    if not os.path.isdir(tokenizer_path):
        tokenizer_path = "google/umt5-xxl"
    with torch.device('meta'):
        model = umt5_xxl(encoder_only=True, return_tokenizer=False,
                         dtype=torch.bfloat16, device='meta')
    model.eval().requires_grad_(False)
    model.to_empty(device='cpu')
    state = torch.load(cfg.t5_ckpt, map_location='cpu')
    model.load_state_dict(state)
    t5 = T5EncoderModel.__new__(T5EncoderModel)
    t5.text_len = cfg.text_len
    t5.dtype = torch.bfloat16
    t5.device = torch.device('cpu')
    t5.checkpoint_path = cfg.t5_ckpt
    t5.tokenizer_path = tokenizer_path
    t5.model = model
    t5.tokenizer = HuggingfaceTokenizer(
        name=tokenizer_path, seq_len=cfg.text_len, clean='whitespace')
    return t5


# --------------------------------------------------------------------------- #
# I2V native image conditioning (Wan2.1-I2V): CLIP visual branch + y
# --------------------------------------------------------------------------- #
def _patch_clip_sdpa():
    """The vendored Wan CLIP vision tower calls flash_attn 2 directly; this box
    has no flash_attn. Replace it with a torch SDPA functional so the frozen
    CLIP visual encoder runs (only used for I2V image tokens)."""
    try:
        from wan.modules import clip as _clip_mod
    except Exception:
        return
    if getattr(_clip_mod, '_sdpa_patched', False):
        return
    def _sdpa(q, k, v, *a, **kw):
        # Wan CLIP SelfAttention calls flash_attention with 5D q/k/v
        # [B, S, heads, hd]; SDPA wants [B, heads, S, hd].
        q = q.permute(0, 2, 1, 3); k = k.permute(0, 2, 1, 3); v = v.permute(0, 2, 1, 3)
        out = F.scaled_dot_product_attention(
            q, k, v, is_causal=bool(kw.get('causal', False)))
        return out.permute(0, 2, 1, 3)
    _clip_mod.flash_attention = _sdpa
    _clip_mod._sdpa_patched = True


def load_wan_clip_i2v(clip_pth: str, device):
    """Frozen Wan I2V CLIP-H vision tower (we only need the visual branch).

    Built on meta so the ~several-B-parameter constructor's CPU kaiming init
    (single-threaded, minutes and then overwritten by the checkpoint) is
    skipped; materialize empty -> copy checkpoint -> move to device.
    """
    _patch_clip_sdpa()
    from wan.modules.clip import clip_xlm_roberta_vit_h_14
    with torch.device('meta'):
        clip = clip_xlm_roberta_vit_h_14(device='meta',
                                         dtype=torch.bfloat16)
    clip.to_empty(device='cpu')
    state = torch.load(clip_pth, map_location='cpu')
    clip.load_state_dict(state)
    clip = clip.to(device).eval().requires_grad_(False)
    return clip


# --------------------------------------------------------------------------- #
# Hand-rolled LoRA (no peft dependency)
# --------------------------------------------------------------------------- #
class LoraLinear(nn.Module):
    """LoRA wrapper over a frozen ``nn.Linear``.

    The LoRA factors are kept in FP32 (not the bf16 base dtype). With a small
    learning rate, bf16 LoRA factors quantise most updates away (the bug that
    made the adapter/LoRA silently stop learning); the FP32 factors accumulate
    updates correctly and are only cast to bf16 for the matmul as needed.
    """

    def __init__(self, base: nn.Linear, rank: int, alpha: int,
                 dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.scaling = alpha / rank
        for p in base.parameters():
            p.requires_grad = False
        # Explicit FP32 LoRA factors regardless of the base weight dtype.
        self.lora_A = nn.Parameter(
            torch.zeros(rank, base.in_features, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.lora_B = nn.Parameter(
            torch.zeros(base.out_features, rank, dtype=torch.float32))
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        base_out = self.base(x)
        # Use the factors' live dtype: fp32 standalone (fp32 accumulation) or
        # bf16 under FSDP forward (FSDP keeps fp32 masters + fp32 grad reduce).
        fdtype = self.lora_A.dtype
        xf = self.dropout(x).to(fdtype)
        lora_out = F.linear(F.linear(xf, self.lora_A), self.lora_B)
        return base_out + (self.scaling * lora_out).to(base_out.dtype)


# WanModel's attention projections are literally named q/k/v/o (see
# WanSelfAttention/WanCrossAttention in the vendored model.py). Restrict to
# those leaves *inside an attn module* so unrelated Linears (ffn.0, ffn.2,
# text_embedding, time_projection, head) stay untouched.
_ATTN_PROJ_LEAVES = {'q', 'k', 'v', 'o'}


def inject_lora(model: nn.Module, rank: int = 32, alpha: int = 64,
                dropout: float = 0.0):
    """Wrap every attention Q/K/V/O projection of a WanModel with LoRA."""
    for name, m in list(model.named_modules()):
        parent_name = name.rsplit('.', 1)[0]
        leaf = name.rsplit('.', 1)[-1]
        if (isinstance(m, nn.Linear) and leaf in _ATTN_PROJ_LEAVES
                and 'attn' in parent_name):
            parent = (model if parent_name == '' else
                      model.get_submodule(parent_name))
            setattr(parent, leaf, LoraLinear(m, rank, alpha, dropout))


def freeze_non_lora(model: nn.Module):
    """Freeze everything except the trainable LoRA + camera-control params."""
    for n, p in model.named_parameters():
        p.requires_grad = (
            'lora_' in n
            or 'cam_proj' in n or 'cam_gate' in n
            or 'camera_encoder' in n)


# Wan/FlowMatch schedulers define t=0 as data and t=1 as noise.
FLOW_PARAMETERIZATION = "noise_at_t1_v_noise_minus_data_v1"


def flow_match_path(data: torch.Tensor, noise: torch.Tensor,
                    t: torch.Tensor):
    """Return x(t) and dx/dt for the scheduler's data-to-noise path."""
    x_t = (1 - t) * data + t * noise
    velocity = noise - data
    return x_t, velocity


# --------------------------------------------------------------------------- #
# Flow-Matching wrapper
# --------------------------------------------------------------------------- #
class WanFlowMatching:
    """Wan-2.1 diffusion wrapper for the unified latent G.

    Plain class (not ``nn.Module``): the DiT is the only trainable module;
    VAE/T5 stay frozen and default to CPU.
    """

    def __init__(self, cfg: WanConfig, cond_encoder=None, dit=None,
                 latent_preprocessor=None):
        """Build flow matching directly on the unified scene latent.

        ``dit=None``(默认):按上述流程从 ckpt 构建 + LoRA + freeze。
        ``dit=<模块>``:注入外部已构建的 DiT(FSDP evaluation——rank0 真载 +
        pre-wrap 载 dit_lora 后 FSDP(sync_module_states=True) 广播到全 rank,
        LoRA/freeze 由调用方负责),本方法跳过 load/inject/freeze/to。VAE/T5/
        cond_encoder 仍按标准流程装配。
        """
        self.cfg = cfg
        self.dtype = getattr(torch, cfg.dtype) if isinstance(cfg.dtype, str) \
            else cfg.dtype
        if dit is not None:
            self.dit = dit
        else:
            ckpt_dir = cfg.ckpt_dir_14b if cfg.model_size == '14B' \
                else cfg.ckpt_dir_1_3b
            self.dit = load_pretrained_wan(cfg, ckpt_dir)
            inject_lora(self.dit, cfg.lora_rank, cfg.lora_alpha, cfg.lora_dropout)
            freeze_non_lora(self.dit)
            self.dit.to(dtype=self.dtype)
        self.vae = load_wan_vae(cfg)
        # Shape checks can use zero text embeddings without loading T5.
        self.t5 = None if cfg.skip_t5 else load_wan_t5(cfg)
        # Gen3R-style condition encoder (frozen E_adp + projection
        # head). When set, ``training_loss`` / ``sample`` prepend its visual
        # tokens to the text context within the 512-token budget.
        self.cond_encoder = cond_encoder
        # Optional ASG-v2 local A/G/S attention.  It transforms only the noisy
        # input seen by Wan; the clean flow-matching target remains unchanged.
        self.latent_preprocessor = latent_preprocessor
        self.text_bank = None
        self.alignment_aux = None
        self.semantic_slots_unknown = False
        self.geometry_flow_weight = 1.0
        # Number of equal-width canvas tiles (2 = A|G, 3 = A|G|S). Drives the
        # Plucker ray-map width; shared-RoPE wraps width at one tile (16).
        self.canvas_parts = 2
        # Detect I2V from the resolved checkpoint config. When I2V, observed
        # views are conditioned through the NATIVE image branch (y = mask +
        # condition latent, plus CLIP image tokens) instead of the T2V
        # cond_encoder-into-text workaround.
        _ckdir = cfg.ckpt_dir_14b if cfg.model_size == '14B' else cfg.ckpt_dir_1_3b
        try:
            with open(os.path.join(_ckdir, 'config.json')) as _f:
                self.i2v = json.load(_f).get('model_type', 't2v') == 'i2v'
        except Exception:
            self.i2v = False
        self.clip_pth = os.path.join(
            _ckdir, 'models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth')
        self._clip = None
        self._neutral = None
        # A|G width-concatenated canvas (latent width 64 -> 32 patch columns):
        # bind the G (right) half to the A (left) half pixel-by-pixel by sharing
        # RoPE, per Gen3R. 16 = half of the 32 patch columns.
        import wan.modules.model as _wan_model
        _wan_model.SHARED_ROPE_HALF_W = 16

        # Standalone NON-FSDP camera branch (Gen3R T_cam). Plucker ray encoder +
        # projection -> per-token additive bias at the DiT input. Held OUTSIDE the
        # FSDP-wrapped DiT so no trainable fp32 param lives in a mixed-dtype FSDP
        # unit (root cause of the torch2.1 SIGSEGV). Params join the wan optimizer
        # group and are grad-all-reduced across ranks in the train loop.
        from wan.modules.model import CameraConditionEncoder as _CCE
        try:
            with open(os.path.join(_ckdir, 'config.json')) as _cf:
                _cam_dim_out = json.load(_cf)['dim']
        except Exception:
            _cam_dim_out = 5126
        try:
            with open(os.path.join(_ckdir, 'config.json')) as _cf:
                _cam_nL = json.load(_cf).get('num_layers', 40)
        except Exception:
            _cam_nL = 40
        self.cam_enc = _CCE(384)
        # LayerNorm on camera tokens => stable unit-scale input to the projection
        # regardless of Plucker moment magnitude (camera centers vary in world
        # units; the moment was previously unnormalized -> unstable bias scale).
        self.cam_tok_norm = nn.LayerNorm(384, dtype=torch.float32)
        self.cam_proj_in = nn.Linear(384, _cam_dim_out, dtype=torch.float32)
        # Scale projection so its output has a MEANINGFUL std (~0.5) from step 0.
        # Old init std 0.02/sqrt(384) gave bias std ~0.02; with the per-layer
        # gain the effective bias was ~1e-3 vs hidden ~1 (~1000x too small), so
        # the camera was ignored.
        nn.init.normal_(self.cam_proj_in.weight, std=(0.5 / (384 ** 0.5)))
        nn.init.zeros_(self.cam_proj_in.bias)
        # Per-layer gate, LOWER-BOUNDED so the optimizer cannot collapse it to
        # zero (the previous free scalar was driven 0.05 -> 0.006 and killed the
        # camera). gain = 0.05 + 0.05*softplus(raw)/softplus(0); raw=0 -> 0.10,
        # floor 0.05.
        self.cam_layer_raw = nn.Parameter(
            torch.zeros(_cam_nL, dtype=torch.float32))
        self._cam_on_dev = False
        # Tiny auxiliary segmentation head on the S latent (1x1 conv 16->21)
        # for a palette classification CE loss. Standalone, outside FSDP.
        self.seg_head = nn.Conv2d(16, 21, kernel_size=1)
        nn.init.normal_(self.seg_head.weight, std=0.01)
        nn.init.zeros_(self.seg_head.bias)
        self._seg_on_dev = False

    def dit_to(self, device):
        self.dit.to(device)
        return self

    def seq_len(self, s: int) -> int:
        """Padded token length after the (1,2,2) patchify of the latent grid."""
        g = self.cfg.wan_latent_grid
        return s * (g // 2) * (g // 2)

    @staticmethod
    def latent_seq_len(z):
        """Wan patch-token count for a possibly rectangular latent canvas."""
        return z.shape[2] * (z.shape[3] // 2) * (z.shape[4] // 2)

    def _cam_bias(self, cam_rays, device):
        """Per-token camera bias from Plucker rays (Gen3R T_cam); None when the
        camera condition is dropped for this step."""
        if cam_rays is None:
            return None
        if not self._cam_on_dev:
            self.cam_enc.to(device=device, dtype=torch.float32)
            self.cam_tok_norm.to(device=device, dtype=torch.float32)
            self.cam_proj_in.to(device=device, dtype=torch.float32)
            self.cam_layer_raw.data = self.cam_layer_raw.data.to(device)
            self._cam_on_dev = True
        # TRAINABLE standalone branch (outside FSDP; grads manually all-reduced
        # in the train loop, same pattern as seg_head). Per-layer lower-bounded
        # gains are applied inside the DiT block loop.
        with torch.amp.autocast(device_type=device.type, enabled=False):
            tok = self.cam_enc(cam_rays.float())            # [B, L, 384]
            tok = self.cam_tok_norm(tok)                    # unit-scale tokens
            bias = self.cam_proj_in(tok)                    # [B, L, dim], std~0.5
            return bias

    def cam_gains(self):
        """Lower-bounded positive per-layer camera gate (cannot be driven to 0)."""
        return 0.05 + 0.05 * (F.softplus(self.cam_layer_raw) / 0.6931472)

    def camera_seg_state(self):
        """Serializable standalone (non-FSDP) camera + seg-head params."""
        return {
            "cam_enc": self.cam_enc.state_dict(),
            "cam_tok_norm": self.cam_tok_norm.state_dict(),
            "cam_proj_in": self.cam_proj_in.state_dict(),
            "cam_layer_raw": self.cam_layer_raw.detach().cpu(),
            "seg_head": self.seg_head.state_dict(),
        }

    def load_camera_seg_state(self, s):
        if s is None:
            return
        self.cam_enc.load_state_dict(s["cam_enc"])
        if "cam_tok_norm" in s:
            self.cam_tok_norm.load_state_dict(s["cam_tok_norm"])
        self.cam_proj_in.load_state_dict(s["cam_proj_in"])
        if "cam_layer_raw" in s:
            self.cam_layer_raw.data.copy_(s["cam_layer_raw"])
        self.seg_head.load_state_dict(s["seg_head"])

    # ---- I2V native condition helpers ----------------------------------- #
    def _ensure_clip(self, device):
        if self._clip is None:
            self._clip = load_wan_clip_i2v(self.clip_pth, device)
        return self._clip

    def _neutral_canvas(self, x1, device):
        """Neutral per-view canvas tiles: mid-gray A, zero G, background S."""
        h, w = x1.shape[-2], x1.shape[-1]
        parts = w // h
        if self._neutral is None or self._neutral.shape[-1] != w:
            px = h * 8                                   # one square tile, pixels
            gray = torch.zeros(3, 1, px, px, device=device)
            black = torch.full((3, 1, px, px), -1.0, device=device)
            with torch.no_grad(), torch.autocast(device.type,
                                                dtype=torch.bfloat16):
                a0 = self.vae.encode([gray])[0]           # [16,1,h,h]
                s0 = self.vae.encode([black])[0]          # background seg latent
            g0 = torch.zeros(16, 1, h, h, device=device, dtype=a0.dtype)
            tiles = [a0, g0, s0]
            self._neutral = torch.cat(tiles[:parts], dim=-1).to(torch.bfloat16)
        return self._neutral

    def _build_y(self, x1, view_mask, warp_a=None, warp_vis=None):
        """Native I2V y = [mask4, condition latent16] per view -> list[B].

        Observed views supply their A and G tiles. Target views additionally
        receive the GEOMETRY-WARPED A latent with a *per-pixel* coverage mask
        (geometry-guided latent inpainting through the native hard channel):
        where the warp is valid the DiT copies the reprojected content, holes
        are generated. S tile is always neutral (segmentation never fed).
        """
        device = x1.device
        B, _, V, h, w = x1.shape
        base = self._neutral_canvas(x1, device)[None].expand(B, 16, V, h, w)
        y_lat = base.clone()
        obs = view_mask[:, None, :, None, None].to(torch.bool)
        xd = x1.to(base.dtype)
        # A tile = columns [0, h); G tile = [h, 2h); S tile stays neutral.
        y_lat[..., :h] = torch.where(obs, xd[..., :h], y_lat[..., :h])
        y_lat[..., h:2 * h] = torch.where(obs, xd[..., h:2 * h],
                                          y_lat[..., h:2 * h])
        if warp_a is not None and warp_vis is not None:
            visb = warp_vis.to(torch.bool)                  # [B,1,V,h,h]
            nonobs = ~obs
            put = visb & nonobs                             # only valid, non-obs
            warped = warp_a.to(base.dtype)
            y_lat[..., :h] = torch.where(put, warped, y_lat[..., :h])
            _one = torch.ones((), dtype=y_lat.dtype, device=device)
            _zero = torch.zeros((), dtype=y_lat.dtype, device=device)
            mA = torch.where(obs, _one, visb.to(y_lat.dtype))
            mG = torch.where(obs, _one, _zero).expand(B, 1, V, h, h)
            mS = (torch.zeros(B, 1, V, h, h, device=device, dtype=y_lat.dtype)
                  if self.semantic_slots_unknown else
                  torch.where(obs, _one, _zero).expand(B, 1, V, h, h))
            cover = torch.cat([mA, mG, mS], dim=-1)        # [B,1,V,h,3h]
            msk = cover.expand(B, 4, V, h, 3 * h)
        else:
            msk = view_mask[:, None, :, None, None].expand(B, 4, V, h, w)
            msk = msk.to(y_lat.dtype).clone()
            if self.semantic_slots_unknown:
                msk[..., 2*h:] = 0
        y = torch.cat([msk, y_lat], dim=1)                 # [B,20,V,h,w]
        return [y[i].contiguous() for i in range(B)]

    def _build_clip(self, cond_imgs, view_mask):
        """CLIP-H tokens of observed frames -> [B, nobs*257, 1280] (padded)."""
        device = cond_imgs.device
        clip = self._ensure_clip(device)
        frames, counts = [], []
        for i in range(cond_imgs.shape[0]):
            idxs = view_mask[i].nonzero(as_tuple=True)[0]
            frames.append(cond_imgs[i, idxs])                # [nobs,3,H,W]
            counts.append(len(idxs))
        B = cond_imgs.shape[0]
        total = int(sum(counts))
        if total == 0:
            allf = torch.zeros(1, 3, cond_imgs.shape[-2],
                               cond_imgs.shape[-1], device=device)
        else:
            allf = torch.cat(frames, 0)
        size = (clip.visual.image_size,) * 2
        u = F.interpolate(allf, size=size, mode="bicubic",
                          align_corners=False) * 0.5 + 0.5
        mean = u.new_tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
        std = u.new_tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
        u = (u - mean) / std
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
            f = clip.visual(u, use_31_block=True)            # [N,257,1280]
        if total == 0:
            return f.reshape(1, 257, 1280).expand(B, -1, -1).contiguous()
        f = f.reshape(-1, 1280)                              # [N*257,1280]
        feats, pos = [], 0
        for c in counts:
            n = int(c) * 257
            feats.append(f[pos:pos + n]); pos += n
        maxn = max(x.shape[0] for x in feats)
        out = torch.zeros(len(feats), maxn, 1280, device=device,
                          dtype=torch.bfloat16)
        for i, x in enumerate(feats):
            out[i, : x.shape[0]] = x
        return out

    # ---- Camera-control (Gen3R / VideoX-Fun): Plucker ray maps ---------- #
    @staticmethod
    def _plucker_rays(intr, extr, latent_h=32, latent_w=32, img_stride=8,
                     parts=2):
        """World-frame Plucker ray maps for an A|G width-concatenated canvas.

        Args:
            intr: [B,V,3,3] intrinsics in pixel units.
            extr: [B,V,4,4] camera-to-world (c2w) poses; frame 0 is identity.
        Returns:
            [B,6,V,latent_h,latent_w*parts] ray maps with identical tile
            halves: channels are ray direction (3, unit) then Plucker moment (3).
        """
        B, V = intr.shape[:2]
        dev = intr.device
        ys = torch.arange(latent_h, device=dev) * img_stride + img_stride / 2
        xs = torch.arange(latent_w, device=dev) * img_stride + img_stride / 2
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
        pix = torch.stack([grid_x, grid_y, torch.ones_like(grid_x)], -1)
        pix = pix.reshape(-1, 3).float()                    # [h*w,3]
        kinv = torch.linalg.inv(intr.float())              # [B,V,3,3]
        d_cam = torch.einsum('bvij,nj->bvni', kinv, pix)   # [B,V,h*w,3]
        R = extr[..., :3, :3].float()
        d_w = torch.einsum('bvij,bvni->bvni', R, d_cam)
        d_w = F.normalize(d_w, dim=-1)
        o = extr[..., :3, 3].float()                       # camera center (c2w)
        m = torch.cross(o.unsqueeze(2).expand_as(d_w), d_w, dim=-1)
        rays = torch.cat([d_w, m], -1).reshape(B, V, latent_h, latent_w, 6)
        rays = rays.permute(0, 4, 1, 2, 3).contiguous()    # [B,6,V,h,w]
        return torch.cat([rays] * parts, dim=-1)           # identical tile halves

    def _camera_rays(self, intr, extr):
        """Build ray maps, or None when the camera condition is dropped/off."""
        if intr is None or extr is None:
            return None
        if intr.abs().sum() == 0 or extr.abs().sum() == 0:
            return None
        rays = self._plucker_rays(intr, extr, parts=self.canvas_parts)
        return rays.to(device=extr.device)

    @torch.no_grad()
    def encode_text(self, prompts):
        """UMT5 text conditioning -> list of [L, 4096] tensors (CPU)."""
        return self.t5(prompts, torch.device('cpu'))

    def _encode_cached(self, prompts, device):
        """T5 embeddings for ``prompts`` with each unique prompt encoded once.

        UMT5-XXL is a ~13B encoder; running it on CPU takes minutes per call,
        and ``_build_context`` was re-encoding every training step, pinning the
        CPU while the GPU sat idle (no step ever finished). Encode each unique
        prompt ONCE on the GPU (shuttle the T5 model there and straight back),
        keep the [L,4096] result on CPU, and move a per-batch copy to device.
        """
        if not hasattr(self, '_text_cache'):
            self._text_cache = {}
        missing = list(dict.fromkeys(p for p in prompts
                                     if p not in self._text_cache))
        if missing:
            assert self.t5 is not None, 'T5 not loaded (skip_t5 / text_bank?)'
            self.t5.model.to(device)
            try:
                with torch.autocast(device.type, dtype=torch.bfloat16):
                    embs = self.t5(missing, device)
            finally:
                self.t5.model.to(self.t5.device)
                torch.cuda.empty_cache()
            for p, e in zip(missing, embs):
                self._text_cache[p] = e.detach().to('cpu')
        return [self._text_cache[p].to(device) for p in prompts]

    def _build_context(self, prompts, cond_imgs, cond_intr, cond_extr, device,
                       cond_mask=None, cond_semantic=None, cond_text_weights=None):
        """Build the per-element [L, 4096] context list for Wan DiT cross-attn.

        Gen3R-style: when a condition encoder + context views are given, the
        visual tokens (K per batch element, from the frozen E_adp + projection
        head) are concatenated BEFORE the UMT5 text tokens. WanModel pads every
        element to ``text_len=512``, so K + len(text) must stay <= 512
        (asserted; >512 crashes WanModel with a negative-padding error).
        Conditioning ALWAYS uses zero depth internally (P0-2) — never GT ctx
        depth.
        """
        cfg = self.cfg
        B = len(prompts)
        if cond_imgs is not None:
            assert self.cond_encoder is not None, \
                'cond_imgs given but WanFlowMatching has no cond_encoder'
            vis = self.cond_encoder(cond_imgs, cond_intr, cond_extr, cond_mask, cond_semantic)
            vis = vis.to(device=device, dtype=self.dtype)   # (B, K, 4096) bf16
            K = vis.shape[1]
        else:
            vis = None
            K = 0
        if self.text_bank is not None:
            bank = self.text_bank.to(device=device, dtype=self.dtype)
            if bank.ndim == 2: bank = bank[:, None, :]
            if cond_text_weights is None:
                weights = torch.full((B, bank.shape[0]), 1.0 / bank.shape[0], device=device, dtype=bank.dtype)
            else:
                weights = cond_text_weights.to(device=device, dtype=bank.dtype)
                weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-6)
            text = [torch.einsum("c,ctd->td", weights[i], bank) for i in range(B)]
        elif self.t5 is None:
            # skip_t5 smoke path: dummy zeros text conditioning (shape-only).
            # With cond views the text part is empty; without cond it is the
            # Full [text_len, 4096] zero embedding for shape checks.
            L = 0 if vis is not None else cfg.text_len
            text = [torch.zeros(L, 4096, dtype=self.dtype, device=device)
                    for _ in range(B)]
        else:
            text = self._encode_cached(prompts, device)
            if K:
                text = [t[: cfg.text_len - K] for t in text]
        context = []
        for i in range(B):
            context.append(torch.cat([vis[i], text[i]], dim=0)
                           if vis is not None else text[i])
            assert context[-1].size(0) <= cfg.text_len, (
                f'context {context[-1].size(0)} > text_len {cfg.text_len} '
                f'(vis K={K}); WanModel pads to text_len and would crash')
        return context

    def training_loss(self, g: torch.Tensor, prompts,
                      cond_imgs=None, cond_intr=None, cond_extr=None,
                      t=None, cond_mask=None, cond_semantic=None):
        """Flow-Matching (velocity) objective on G in the Wan latent grid.

        Args:
            g: unified latent ``(B, S, 16, 16, c_g)``, resampled to Wan's grid.
            prompts: list[str] of length B.
            cond_imgs: optional (B, C_ctx, 3, H, W) [-1,1] context views; when
                given, cond_intr/cond_extr must be supplied too and the
                condition encoder's visual tokens are prepended to the text
                context (zero-depth conditioning, P0-2).
            cond_intr: optional (B, C_ctx, 3, 3).
            cond_extr: optional (B, C_ctx, 4, 4).
            t: optional (B,) float in [0, 1]; else sampled uniformly.
        Returns:
            (loss, details) where details = dict(x_t, pred, v).
        """
        cfg = self.cfg
        device = g.device
        B, S = g.shape[:2]
        x1 = resample_to_wan_grid(g, cfg.wan_latent_grid)
        return self.training_loss_latent(
            x1, prompts, cond_imgs, cond_intr, cond_extr,
            t=t, cond_mask=cond_mask, cond_semantic=cond_semantic)

    def _semantic_condition(self, features, intr, poses, images):
        if self.alignment_aux is None or features is None:
            return None, None
        return self.alignment_aux.tokens(features, intr[:, :2], poses[:, :2], images.shape[-2:])

    def training_loss_latent(self, x1: torch.Tensor, prompts,
                             cond_imgs=None, cond_intr=None, cond_extr=None,
                             t=None, cond_mask=None, cond_semantic=None,
                             cond_text_weights=None,
                             warp_a=None, warp_vis=None, cond_canvas=None,
                             geometry_flow_mask=None):
        """Flow matching directly on ``[B,16,V,H,W]`` Wan latent canvases.

        This is the A|G|S path: the three 32-pixel tiles are concatenated along
        width, so the native 16-channel pretrained patch/head weights are kept.
        """
        cfg = self.cfg
        device = x1.device
        B = x1.shape[0]
        self.canvas_parts = x1.shape[-1] // x1.shape[-2]
        x0 = torch.randn_like(x1)
        t_norm = torch.rand(B, device=device) if t is None else t
        t_norm = t_norm[:, None, None, None, None]
        # FlowMatch/Wan convention: t=0 is clean data and t=1 is noise.
        # Sampling starts at t=1000 (noise) and integrates toward t=0.
        x_t, v = flow_match_path(x1, x0, t_norm)
        # Reentrant checkpoint only tracks autograd when a checkpointed input
        # requires grad; the canvas x_t otherwise has no grad (VAE frozen),
        # which would starve LoRA/camera grads in the early blocks.
        x_t.requires_grad_(True)
        t_model = (t_norm * 1000.0).reshape(B)  # Wan num_train_timesteps=1000
        # WanModel relies on autocast: blocks deliberately keep activations
        # fp32 (norm1(x).float() etc.) and the Linear/Conv weights are bf16, so
        # the projections only work under a bf16 autocast region. Time
        # embedding re-enters fp32 via its own inner autocast; pred returns
        # fp32. The explicit x_dit cast is belt-and-suspenders.
        x_model = (self.latent_preprocessor(x_t)
                   if self.latent_preprocessor is not None else x_t)
        x_dit = [x_model[i].to(dtype=self.dtype) for i in range(B)]
        # I2V: visual conditioning goes through the native image branch (y+CLIP),
        # not the T2V cond_encoder-into-text path -> build text-only context.
        ctx_imgs = None if self.i2v else cond_imgs
        context = self._build_context(prompts, ctx_imgs, cond_intr, cond_extr,
                                      device, cond_mask, cond_semantic, cond_text_weights)
        # camera-control ray maps for ALL frames (observed + target); None when
        # the camera condition is dropped for this training step.
        cam_rays = self._camera_rays(cond_intr, cond_extr)
        cam_bias = self._cam_bias(cam_rays, device)
        semantic_fea, semantic_gain = self._semantic_condition(cond_semantic, cond_intr, cond_extr, cond_imgs)
        extra = (dict(semantic_fea=semantic_fea, semantic_gain=semantic_gain,
                      return_feature_layer=self.alignment_aux.layer)
                 if self.alignment_aux is not None else {})
        with torch.autocast(device_type=device.type, dtype=self.dtype):
            if self.i2v:
                # A three-view teacher must never supply observation G conditions.
                if self.alignment_aux is not None and cond_canvas is None:
                    raise ValueError('Joint training requires an observed-only condition canvas')
                y = self._build_y(x1 if cond_canvas is None else cond_canvas, cond_mask, warp_a, warp_vis)
                clip_fea = self._build_clip(cond_imgs, cond_mask)
                pred = self.dit(x_dit, t_model, context,
                                seq_len=self.latent_seq_len(x1),
                                clip_fea=clip_fea, y=y,
                                cam_rays=cam_rays, cam_bias=cam_bias,
                                cam_gain=(self.cam_gains()
                                          if cam_bias is not None else None), **extra)
            else:
                pred = self.dit(x_dit, t_model, context,
                                seq_len=self.latent_seq_len(x1),
                                cam_rays=cam_rays, cam_bias=cam_bias,
                                cam_gain=(self.cam_gains()
                                          if cam_bias is not None else None), **extra)
        hidden = grid = None
        if self.alignment_aux is not None:
            pred, hidden, grid = pred
        error = (torch.stack(pred) - v.float()).square()
        if self.alignment_aux is not None:
            tile_losses = [part.mean() for part in error.chunk(3, -1)]
            fraction=1.
            if geometry_flow_mask is not None:
                mask=geometry_flow_mask.float().detach()
                if mask.shape != (B,):
                    raise ValueError('Geometry teacher mask must have one value per sample')
                g_errors=error.chunk(3,-1)[1].flatten(1).mean(1)
                tile_losses[1]=(g_errors*mask).sum()/mask.sum().clamp_min(1)
                fraction=mask.mean()
            loss = (tile_losses[0] + self.geometry_flow_weight * fraction * tile_losses[1] + tile_losses[2]) / (2 + self.geometry_flow_weight*fraction)
        else:
            loss = error.mean()
        ctx_max = max(c.abs().max().item() for c in context)
        return loss, dict(x_t=x_t, pred=pred, v=v, t=t_norm, ctx_max=ctx_max, hidden=hidden, grid=grid)

    @torch.no_grad()
    def sample(self, prompts, cond_imgs=None, cond_intr=None, cond_extr=None,
               steps: int = 50, guide_scale: float = 1.0, shift: float = 5.0,
               seed: int = None, S: int = None, canvas_parts: int = 1,
               cond_mask=None, cond_semantic=None, cond_text_weights=None,
               cond_canvas=None, warp_a=None, warp_vis=None):
        """Reverse flow-matching sampler.

        Returns the generated unified latent ``(B,S,16,16,c_g)``.

        Port of ``WanT2V.generate``'s shifted-FM UniPC loop
        (``wan/utils/fm_solvers_unipc.py::FlowUniPCMultistepScheduler``). With a
        condition encoder, the context views are encoded (zero-depth, P0-2) and
        prepended to the text tokens, so this closes the "text + images ->
        generated latent -> D_adp decode" loop. ``guide_scale>1`` enables
        classifier-free guidance with a zero conditioning context.
        """
        cfg = self.cfg
        device = next(self.dit.parameters()).device
        B = len(prompts)
        self.canvas_parts = canvas_parts
        if S is None:
            S = (cond_imgs.shape[1] + 1) if cond_imgs is not None \
                else cfg.num_views

        seed_g = None
        if seed is not None:
            seed_g = torch.Generator(device=device)
            seed_g.manual_seed(seed)

        _ctx_imgs = None if self.i2v else cond_imgs
        context = self._build_context(
            prompts, _ctx_imgs, cond_intr, cond_extr, device, cond_mask,
            cond_semantic=cond_semantic, cond_text_weights=cond_text_weights)
        L = cfg.text_len
        context_null = [torch.zeros(L, 4096, dtype=self.dtype, device=device)
                        for _ in range(B)]

        latents = [
            torch.randn(cfg.latent_c, S, cfg.wan_latent_grid,
                        cfg.wan_latent_grid * canvas_parts, dtype=torch.float32,
                        device=device, generator=seed_g)
            for _ in range(B)
        ]

        scheduler = FlowUniPCMultistepScheduler(
            num_train_timesteps=1000, shift=1, use_dynamic_shifting=False)
        scheduler.set_timesteps(steps, device=device, shift=shift)
        seq_len = self.latent_seq_len(torch.stack(latents))

        y_i2v = clip_i2v = None
        if self.i2v:
            if cond_canvas is not None:
                clean_canvas = cond_canvas
            else:
                clean_canvas = torch.zeros_like(torch.stack(latents))
                for i in range(B):
                    idxs = cond_mask[i].nonzero(as_tuple=True)[0]
                    if len(idxs) == 0:
                        continue
                    with torch.autocast(device.type, dtype=torch.bfloat16):
                        frames = self.vae.encode(
                            [cond_imgs[i, j][:, None] for j in idxs])
                    for k, j in enumerate(idxs):
                        clean_canvas[i, :, j, :, : clean_canvas.shape[-1] // 2] = frames[k][:, 0]
            y_i2v = self._build_y(clean_canvas, cond_mask, warp_a, warp_vis)
            clip_i2v = self._build_clip(cond_imgs, cond_mask)

        # camera-control ray maps for the full sequence (observed + requested
        # target views); kept for both cond/uncond calls, like y/CLIP.
        cam_rays = self._camera_rays(cond_intr, cond_extr)
        # Inference must inject the SAME per-layer camera bias as training.
        # Previously only the unused cam_rays was passed -> no camera at all.
        cam_bias = self._cam_bias(cam_rays, device)
        cam_gain = (self.cam_gains() if cam_bias is not None else None)
        semantic_fea, semantic_gain = self._semantic_condition(cond_semantic, cond_intr, cond_extr, cond_imgs)
        extra = (dict(semantic_fea=semantic_fea, semantic_gain=semantic_gain)
                 if semantic_fea is not None else {})

        with torch.autocast(device_type=device.type, dtype=self.dtype):
            for t in scheduler.timesteps:            # int64 (index_for_timestep)
                timestep = torch.full((B,), t, device=device, dtype=torch.long)
                model_latents = torch.stack(latents)
                if self.latent_preprocessor is not None:
                    model_latents = self.latent_preprocessor(model_latents)
                model_latents = list(model_latents)
                noise_pred_cond = self.dit(model_latents, t=timestep,
                                           context=context, seq_len=seq_len,
                                           clip_fea=clip_i2v, y=y_i2v,
                                           cam_rays=cam_rays,
                                           cam_bias=cam_bias,
                                           cam_gain=cam_gain, **extra)
                if guide_scale > 1.0:
                    noise_pred_uncond = self.dit(
                        model_latents, t=timestep, context=context_null,
                        seq_len=seq_len, clip_fea=clip_i2v, y=y_i2v,
                        cam_rays=cam_rays, cam_bias=cam_bias,
                        cam_gain=cam_gain, **extra)
                    noise_pred = torch.stack([
                        u + guide_scale * (c - u)
                        for c, u in zip(noise_pred_cond, noise_pred_uncond)
                    ])                               # (B,C,S,32,32)
                else:
                    noise_pred = torch.stack(list(noise_pred_cond))
                lat = torch.stack(latents)           # (B,C,S,32,32)
                x0 = scheduler.step(noise_pred, t, lat, return_dict=False,
                                    generator=seed_g)[0]
                latents = [x0[i] for i in range(B)]

        result = torch.stack(latents)
        if canvas_parts > 1:
            # Rectangular joint canvases already use the native Wan grid.
            # Resampling here would collapse A|G (or A|G|S) back to a square.
            return result
        return resample_from_wan_grid(result, cfg.latent_grid_g)

    def sample_asg(self, prompts, **kwargs):
        """Generate the native-channel rectangular ``A|G|S`` latent canvas."""
        return self.sample(prompts, canvas_parts=3, **kwargs)
