"""Decoded and cross-view supervision for relative-depth V3."""
import torch
import torch.nn.functional as F


def masked_mean(value, mask):
    mask = mask.to(value.dtype).expand_as(value)
    return (value * mask).sum() / mask.sum().clamp_min(1)


def flow_loss(pred, velocity, weights=(1.,1.,1.), observed=None):
    errors = (torch.stack(pred).float() - velocity.float()).square().chunk(3,-1)
    means = [p.mean() for p in errors]
    if observed is not None:
        means[0] = masked_mean(errors[0], (~observed.bool())[:,None,:,None,None])
    return sum(w*m for w,m in zip(weights,means)) / sum(weights), means


def appearance_pixel_loss(pred, target, target_mask):
    mask = target_mask[:,:,None,None,None]
    l1 = masked_mean((pred-target).abs(), mask)
    gx = (pred[...,1:]-pred[...,:-1]) - (target[...,1:]-target[...,:-1])
    gy = (pred[...,1:,:]-pred[...,:-1,:]) - (target[...,1:,:]-target[...,:-1,:])
    return l1, masked_mean(gx.abs(),mask) + masked_mean(gy.abs(),mask)


def depth_pixel_loss(pred_rgb, gt_rgb, pred_relative, gt_relative, valid):
    color = masked_mean((pred_rgb-gt_rgb).abs(), valid[:,:,None])
    error = (pred_relative-gt_relative).abs() / gt_relative.clamp_min(1e-3)
    return color, masked_mean(error,valid)


def palette_logits(rgb, colors):
    table = rgb.new_tensor([(0,0,0),*colors]).float() / 255.
    pixel = ((rgb.float()+1)*.5).movedim(-3,-1)
    return (-((pixel.unsqueeze(-2)-table).square().sum(-1)) / .02).movedim(-1,-3)


def training_palette_logits(rgb, colors):
    # Expand ||pixel-color||^2 without the large [..., classes, 3] temporary.
    # Inference retains palette_logits, including its original tie-breaking arithmetic.
    with torch.autocast(rgb.device.type,enabled=False):
        table = rgb.new_tensor([(0,0,0),*colors]).float() / 255.
        pixel = (rgb.float()+1)*.5
        dot = torch.einsum('...chw,kc->...khw',pixel,table)
        pixel_norm = pixel.square().sum(-3,keepdim=True)
        color_norm = table.square().sum(-1).reshape(-1,1,1)
        return (2*dot-pixel_norm-color_norm)/.02


def palette_ce_loss(rgb, labels, colors, logits=None):
    if logits is None:logits = palette_logits(rgb,colors)
    flat = logits.reshape(-1,logits.shape[-3],*logits.shape[-2:])
    target = labels.long().reshape(-1,*labels.shape[-2:])
    if not (target > 0).any():
        return logits.sum()*0
    return F.cross_entropy(flat,target,ignore_index=0)


def cross_view_consistency(rgb, metric_depth, semantic_prob, gt_depth, poses, intr, valid):
    """GT supplies visible correspondences for supervision, never inference."""
    b,views,_,h,w = rgb.shape
    yy,xx = torch.meshgrid(torch.arange(h,device=rgb.device),
                            torch.arange(w,device=rgb.device),indexing="ij")
    pixels = torch.stack((xx,yy,torch.ones_like(xx)),0).float().flatten(1)
    total = rgb.sum()*0
    pairs = 0
    for source in range(views):
        for target in range(views):
            if source == target:
                continue
            with torch.no_grad():
                rays = torch.linalg.inv(intr[:,source].float()) @ pixels[None]
                points = rays * gt_depth[:,source].flatten(1)[:,None]
                transform = torch.linalg.inv(poses[:,target].float()) @ poses[:,source].float()
                target_points = transform[:,:3,:3] @ points + transform[:,:3,3,None]
                z = target_points[:,2].reshape(b,h,w)
                projected = intr[:,target].float() @ target_points
                uv = (projected[:,:2]/projected[:,2:3].clamp_min(1e-6)).reshape(b,2,h,w)
                grid = torch.stack((2*uv[:,0]/(w-1)-1,2*uv[:,1]/(h-1)-1),-1)
                target_gt = F.grid_sample(gt_depth[:,target,None],grid,align_corners=True)[:,0]
                target_valid = F.grid_sample(valid[:,target,None].float(),grid,
                                             mode="nearest",align_corners=True)[:,0] > .5
                visible = valid[:,source] & target_valid & (z > 0)
                visible &= (grid.abs() <= 1).all(-1)
                visible &= (target_gt-z).abs() <= (.02+.02*target_gt)
            warped_rgb = F.grid_sample(rgb[:,target],grid,align_corners=True)
            warped_sem = F.grid_sample(semantic_prob[:,target],grid,align_corners=True)
            warped_depth = F.grid_sample(metric_depth[:,target,None],grid,align_corners=True)[:,0]
            predicted_points = rays * metric_depth[:,source].flatten(1)[:,None]
            predicted_z = (transform[:,:3,:3] @ predicted_points +
                           transform[:,:3,3,None])[:,2].reshape(b,h,w)
            total = total + masked_mean((rgb[:,source]-warped_rgb).abs(),visible[:,None])
            total = total + masked_mean((semantic_prob[:,source]-warped_sem).abs(),visible[:,None])
            total = total + masked_mean((predicted_z-warped_depth).abs() /
                                         target_gt.clamp_min(.1),visible)
            pairs += 1
    return total / max(pairs,1)
