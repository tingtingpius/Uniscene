"""Shared training/inference contract for two-observation joint generation."""
import torch
from torch import nn
import torch.nn.functional as F

from .datasets.semantic_prompt import SCANNET20_COLORS

CONTRACT = 'two_rgb_predicted_warp_lseg_aux_palette21_v1'
GEOMETRY_CONTRACT = 'observed_rgb_metric_sim3_canonical_rays_v1'


def palette_logits(rgb, temperature=.02):
    """RGB [B,V,3,H,W] in [-1,1]; hard argmax is nearest palette color."""
    palette = rgb.new_tensor([(0, 0, 0), *SCANNET20_COLORS]).float() / 127.5 - 1
    return -(rgb.float()[:, :, None] - palette[None, None, :, :, None, None]).square().sum(3) / temperature


def palette_labels(rgb):
    labels = palette_logits(rgb).argmax(2)
    return labels.masked_fill(~torch.isfinite(rgb).all(2), 0)


def masked_mean(value, valid):
    return (value * valid.to(value.dtype)).sum() / valid.sum().clamp_min(1)


def palette_loss(rgb, labels, weights=None, temperature=.02):
    logits = palette_logits(rgb, temperature).flatten(0, 1)
    labels = labels.flatten(0, 1).long()
    if not (labels > 0).any():
        return logits.sum() * 0
    return F.cross_entropy(logits, labels, weight=weights, ignore_index=0)


def decode_train(vae, latent):
    """Frozen VAE with gradients to the input; every view decoded independently."""
    b, c, v, h, w = latent.shape
    videos = latent.permute(0, 2, 1, 3, 4).reshape(b * v, c, h, w)
    frames = torch.stack(vae.decode([x[:, None] for x in videos.to(torch.bfloat16)]))[:, :, 0]
    return frames.reshape(b, v, *frames.shape[1:]).float()


class SemanticAuxiliary(nn.Module):
    """LSeg observation tokens and a training-only Wan feature projection."""
    def __init__(self, wan_dim, layer, use_condition=True):
        super().__init__()
        self.layer, self.use_condition = layer, use_condition
        self.condition = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 1280))
        self.position = nn.Linear(8, 1280, bias=False)
        self.view_embedding = nn.Parameter(torch.zeros(2, 1280))
        self.gate = nn.Parameter(torch.tensor(.01))
        self.student = nn.Conv2d(wan_dim, 512, 1)

    def tokens(self, features, intr, poses, image_size):
        if not self.use_condition:
            return None, None
        b, v, c = features.shape[:3]
        assert v == 2 and c == 512, 'Only the two observed images may provide LSeg conditions'
        flat = F.adaptive_avg_pool2d(features.flatten(0, 1).float(), (8, 8))
        flat = flat.flatten(2).transpose(1, 2).reshape(b, v, 64, c)
        yy, xx = torch.meshgrid(torch.arange(8, device=features.device),
                                torch.arange(8, device=features.device), indexing='ij')
        xy = torch.stack(((xx + .5) / 8, (yy + .5) / 8), -1).reshape(64, 2)
        pixels = torch.cat((xy * xy.new_tensor([image_size[1], image_size[0]]) - .5,
                            torch.ones(64, 1, device=xy.device)), -1)
        rays = torch.linalg.inv(intr.float())[:, :, None] @ pixels[None, None, :, :, None]
        directions = (poses[..., :3, :3].float()[:, :, None] @ rays)[..., 0]
        directions = F.normalize(directions, dim=-1)
        centers = poses[..., :3, 3].float()[:, :, None].expand_as(directions)
        moments = torch.cross(centers, directions, dim=-1)
        position = torch.cat((xy[None, None].expand(b, v, -1, -1), directions, moments), -1)
        out = self.condition(flat) + self.position(position) + self.view_embedding[None, :, None]
        return out.flatten(1, 2), self.gate.tanh()

    def feature_loss(self, hidden, grid, teacher, labels):
        b, v, c, h, w = teacher.shape
        f, gh, gw = map(int, grid)
        assert f == v and gw % 3 == 0
        mid = hidden[:, :f * gh * gw].reshape(b, f, gh, gw, -1)
        mid = mid[:, :, :, 2 * (gw // 3):].permute(0, 1, 4, 2, 3).flatten(0, 1)
        student = self.student(mid.float())
        student = F.interpolate(student, (h, w), mode='bilinear', align_corners=False)
        valid = F.interpolate(labels.flatten(0, 1)[:, None].float(), (h, w), mode='nearest')[:, 0] > 0
        distance = 1 - F.cosine_similarity(student.float(), teacher.flatten(0, 1).float(), dim=1)
        return masked_mean(distance, valid)


def estimate_metric_scale(depth, images, intr, poses, nobs=2, preserve_checkpoint_behavior=False):
    """Legacy observation condition; generated metric readout never uses this."""
    b, _, H, W = depth.shape
    dev = depth.device
    S = 64
    grid = depth.new_tensor([0.6, 0.8, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 3.0, 3.5, 4.0])
    d0 = F.interpolate(depth[:, 0:1], (S, S), mode='bilinear').reshape(b, -1)
    im0 = F.interpolate(images[:, 0], (S, S), mode='bilinear').reshape(b, 3, -1)
    im1 = F.interpolate(images[:, 1], (S, S), mode='bilinear').reshape(b, 3, -1)
    k0 = intr[:, 0].clone(); k0[:, 0, :] *= S / W; k0[:, 1, :] *= S / H
    k1 = intr[:, 1].clone(); k1[:, 0, :] *= S / W; k1[:, 1, :] *= S / H
    yy, xx = torch.meshgrid(torch.arange(S, device=dev), torch.arange(S, device=dev), indexing='ij')
    pix = torch.stack([xx, yy, torch.ones_like(xx)], 0).float().reshape(3, -1)
    best_s = depth.new_ones(b)
    best_err = depth.new_full((b,), 1e9)
    for s in grid:
        xyz = torch.linalg.inv(k0) @ pix[None] * (d0 * s).unsqueeze(1)
        world = poses[:, 0] @ torch.cat([xyz, torch.ones(b, 1, xyz.shape[-1], device=dev)], 1)
        c1 = torch.linalg.inv(poses[:, 1]) @ world
        z = c1[:, 2]
        uv = k1 @ c1[:, :3]
        u = (uv[:, 0] / z.clamp_min(1e-6)).round().long()
        v = (uv[:, 1] / z.clamp_min(1e-6)).round().long()
        valid = (z > 0) & (u >= 0) & (u < S) & (v >= 0) & (v < S)
        idx = (v * S + u).clamp(0, S * S - 1)
        warped = im1.gather(2, idx[:, None].expand(-1, 3, -1))
        err = (warped - im0).abs().mean(1)
        err = (err * valid).sum(1) / valid.sum(1).clamp_min(1)
        if not preserve_checkpoint_behavior:
            err=err.masked_fill(valid.sum(1)<64,float('inf'))
        upd = err < best_err
        best_s = torch.where(upd, s, best_s)
        best_err = torch.where(upd, err, best_err)
    return best_s.view(b, 1, 1, 1)


@torch.no_grad()
def observed_conditions(flow, backbone, geometry, lseg, observed, intr, poses):
    """No target RGB/depth/labels argument; GT is never a prediction condition."""
    from .asg_latent import vae_encode_views
    from .geometry_warp import warp_observed
    from .geometry_registration import observed_anchors
    b, nobs, _, H, W = observed.shape
    assert nobs == 2 and intr.shape[1] == poses.shape[1] == 3
    a_obs = vae_encode_views(flow.vae, observed)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        tokens, start = backbone.encode_tokens(observed.to(torch.bfloat16), intr[:, :2].to(torch.bfloat16))
        g_obs, _, layout = geometry.encoder(tokens, start, sample=False)
        legacy_source=getattr(flow,'geometry_source_contract',GEOMETRY_CONTRACT)=='legacy_observation_warp_v0'
        if legacy_source:
            legacy_depth,_=backbone.vggt.depth_head(tokens,images=observed.to(torch.bfloat16),patch_start_idx=start)
        features = lseg.extract_features(observed.flatten(0, 1)).float()
    features = features.reshape(b, 2, *features.shape[1:])
    anchors=observed_anchors(observed,intr[:,:2],poses[:,:2])
    if legacy_source:
        if legacy_depth.shape[-1]==1:legacy_depth=legacy_depth[...,0]
        depth=legacy_depth.float()*estimate_metric_scale(legacy_depth.float(),observed,intr,poses,nobs,
                                                         preserve_checkpoint_behavior=True)
        source_registration=dict(valid=torch.zeros(b,dtype=torch.bool,device=observed.device),
                                 method=['legacy_observation_warp_v0']*b)
    else:
        source_geometry=generated_geometry(backbone,geometry,g_obs,layout,(H,W),poses[:,:2],
                                           anchors,observed,intr[:,:2])
        depth=source_geometry['depth']
        source_registration=source_geometry['registration']
    a = a_obs.new_zeros(b, 16, 3, 32, 32)
    g = torch.zeros_like(a)
    a[:, :, :2], g[:, :, :2] = a_obs, g_obs.to(a.dtype)
    canvas = torch.cat((a, g, torch.zeros_like(a)), -1)
    mask = observed.new_zeros(b, 3); mask[:, :2] = 1
    imgs = observed.new_zeros(b, 3, 3, H, W); imgs[:, :2] = observed
    warp, visibility = warp_observed(a.float(), depth, intr, poses, nobs=2)
    # Unregistered native geometry must not become a falsely metric target warp.
    if not legacy_source:
        visibility[:,:,2:] &= source_registration['valid'][:,None,None,None,None]
        warp[:,:,2:] *= visibility[:,:,2:]
    return dict(canvas=canvas, mask=mask, images=imgs, semantic=features,
                warp=warp, visibility=visibility, layout=layout, anchors=anchors,
                geometry_registration=source_registration)


def generated_geometry(backbone, geometry, latent, layout, image_size, poses,
                       anchors, observed, intrinsics):
    """Observed-only metric registration; identical training/inference readout."""
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri
    from .geometry_registration import metric_registration, transform_points, transform_extrinsics
    from scripts.train_unified_scene import world_points
    b, _, v = latent.shape[:3]
    dummy = latent.new_zeros(b, v, 3, *image_size)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        tokens = geometry.decoder(latent.to(torch.bfloat16), layout)
        points, _ = backbone.vggt.point_head(tokens, images=dummy, patch_start_idx=layout.patch_start_idx)
        enc = backbone.vggt.camera_head(tokens)[-1]
        extr, _ = pose_encoding_to_extri_intri(enc, image_size)
    registration=metric_registration(points.float(),anchors,observed,intrinsics[:,:2],poses[:,:2])
    world = transform_points(points,registration)
    local = torch.einsum('bvij,bvhwj->bvhwi', poses[..., :3, :3].float().transpose(-1, -2),
                         world - poses[..., :3, 3].float()[:, :, None, None])
    depth=local[...,2]
    # Depth belongs to the requested pixel rays, not the head's implicit focal length.
    canonical=world_points(depth,intrinsics,poses,image_size).permute(0,1,3,4,2)
    return dict(points=canonical, depth=depth, extrinsics=transform_extrinsics(extr,registration),
                native_points=points.float(),registration=registration)


@torch.no_grad()
def predict_joint(flow, backbone, geometry, lseg, observed, intr, poses, prompts,
                  steps=20, seed=123):
    condition = observed_conditions(flow, backbone, geometry, lseg, observed, intr, poses)
    out = flow.sample(prompts, cond_imgs=condition['images'], cond_intr=intr, cond_extr=poses,
                      S=3, canvas_parts=3, cond_mask=condition['mask'], cond_canvas=condition['canvas'],
                      cond_semantic=condition['semantic'], warp_a=condition['warp'],
                      warp_vis=condition['visibility'], steps=steps, seed=seed)
    rgb = decode_train(flow.vae, out[..., :32])
    seg = decode_train(flow.vae, out[..., 64:96])
    geom = generated_geometry(backbone, geometry, out[..., 32:64], condition['layout'],
                              observed.shape[-2:], poses,condition['anchors'],observed,intr)
    flow.geometry_registration=geom['registration']
    return rgb, geom['depth'], palette_labels(seg), seg


def geometry_losses(output, gt_depth, valid, intr, poses):
    from scripts.train_unified_scene import world_points
    target_world = world_points(gt_depth, intr, poses, gt_depth.shape[-2:]).permute(0, 1, 3, 4, 2)
    valid = valid & torch.isfinite(gt_depth) & (gt_depth > 0)
    scale = gt_depth.clamp_min(.1)
    depth = masked_mean((output['depth'] - gt_depth).abs() / scale, valid)
    xyz = masked_mean(F.smooth_l1_loss(output['points'], target_world, reduction='none').mean(-1) / scale, valid)
    target_extr = torch.linalg.inv(poses.float())[..., :3, :]
    camera = F.smooth_l1_loss(output['extrinsics'][..., :3], target_extr[..., :3])
    camera = camera + F.smooth_l1_loss(output['extrinsics'][..., 3], target_extr[..., 3])
    return dict(geometry_depth=depth, geometry_xyz=xyz, geometry_camera=camera)


def reprojection_losses(rgb, depth, probabilities, gt_depth, valid, labels, intr, poses):
    """GT establishes visible correspondences only for losses, never conditions.

    Compare generated RGB/semantics/geometry at the same 3D surface. A semantic
    boundary on a planar wall is allowed; it need not be a depth discontinuity.
    """
    b, v, _, H, W = rgb.shape
    size = (64, 64)
    def resize(x, mode):
        channels = x.shape[2]
        return F.interpolate(x.flatten(0, 1), size, mode=('nearest-exact' if mode == 'nearest' else mode),
                             **({'align_corners': False} if mode == 'bilinear' else {})).reshape(b, v, channels, *size)
    appearance = resize(rgb, 'bilinear')
    semantic = resize(probabilities, 'bilinear')
    predicted = resize(depth[:, :, None], 'bilinear')[:, :, 0]
    truth = resize(gt_depth[:, :, None], 'nearest')[:, :, 0]
    mask = resize(valid[:, :, None].float(), 'nearest')[:, :, 0] > .5
    gt_labels = resize(labels[:, :, None].float(), 'nearest')[:, :, 0].long()
    k = intr.float().clone(); k[..., 0, :] *= 64 / W; k[..., 1, :] *= 64 / H
    k[...,0,2] += .5*(64/W-1); k[...,1,2] += .5*(64/H-1)
    yy, xx = torch.meshgrid(torch.arange(64, device=rgb.device), torch.arange(64, device=rgb.device), indexing='ij')
    pix = torch.stack((xx, yy, torch.ones_like(xx))).float().reshape(1, 3, -1).expand(b, -1, -1)
    rays = torch.linalg.inv(k[:, 2]) @ pix
    xyz = rays * truth[:, 2].reshape(b, 1, -1)
    predicted_xyz = rays * predicted[:, 2].reshape(b, 1, -1)
    zero = (rgb.sum() + depth.sum() + probabilities.sum()) * 0
    losses = dict(reproject_rgb=zero, reproject_semantic=zero, reproject_geometry=zero)
    for source in range(2):
        transform = torch.linalg.inv(poses[:, source].float()) @ poses[:, 2].float()
        xyz_s = transform[:, :3, :3] @ xyz + transform[:, :3, 3:4]
        predicted_s = transform[:, :3, :3] @ predicted_xyz + transform[:, :3, 3:4]
        proj = k[:, source] @ xyz_s
        xy = proj[:, :2] / xyz_s[:, 2:3].clamp_min(1e-6)
        grid = (xy.transpose(1, 2).reshape(b, 64, 64, 2) / 63 * 2 - 1).detach()
        def sample(x, mode='bilinear'):
            return F.grid_sample(x, grid, mode=mode, padding_mode='zeros', align_corners=True)
        z = xyz_s[:, 2].reshape(b, 64, 64)
        source_truth = sample(truth[:, source, None], 'nearest')[:, 0]
        overlap = mask[:, 2] & (sample(mask[:, source, None].float(), 'nearest')[:, 0] > .5)
        overlap &= (grid.abs() <= 1).all(-1) & (z > .001)
        overlap &= (source_truth - z).abs() < (.05 + .05 * z.abs())
        losses['reproject_rgb'] = losses['reproject_rgb'] + masked_mean((appearance[:, 2] - sample(appearance[:, source])).abs().mean(1), overlap) / 2
        source_label = sample(gt_labels[:, source, None].float(), 'nearest')[:, 0].long()
        sem_valid = overlap & (gt_labels[:, 2] > 0) & (source_label == gt_labels[:, 2])
        losses['reproject_semantic'] = losses['reproject_semantic'] + masked_mean((semantic[:, 2] - sample(semantic[:, source])).abs().sum(1), sem_valid) / 2
        predicted_source = sample(predicted[:, source, None])[:, 0]
        error = (predicted_s[:, 2].reshape(b, 64, 64) - predicted_source).abs() / z.abs().clamp_min(.1)
        losses['reproject_geometry'] = losses['reproject_geometry'] + masked_mean(error, overlap) / 2
    return losses
