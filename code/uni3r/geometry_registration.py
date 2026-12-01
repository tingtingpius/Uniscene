"""Metric registration from calibrated observed RGB correspondences only."""
import cv2
import numpy as np
import torch
import torch.nn.functional as F


def _dense_matches(gray0, gray1, k, c2w):
    """Remove known rotation before DIS flow; reject inconsistent/flat pixels."""
    h, w = gray0.shape
    relative = np.linalg.inv(c2w[1]) @ c2w[0]
    homography = k[1] @ relative[:3, :3] @ np.linalg.inv(k[0])
    rotated = cv2.warpPerspective(gray1, np.linalg.inv(homography), (w, h))
    flow = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(gray0, rotated, None)
    backward = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM).calc(rotated, gray0, None)
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    qx, qy = xx+flow[..., 0], yy+flow[..., 1]
    reverse = cv2.remap(backward, qx, qy, cv2.INTER_LINEAR)
    sampled = cv2.remap(rotated, qx, qy, cv2.INTER_LINEAR).astype(np.float32)
    mean = cv2.blur(gray0.astype(np.float32), (5, 5))
    variance = cv2.blur(gray0.astype(np.float32)**2, (5, 5))-mean**2
    keep = ((np.linalg.norm(flow+reverse, axis=-1)<.75) & (np.abs(sampled-gray0)<15)
            & (variance>25) & (qx>3) & (qx<w-4) & (qy>3) & (qy<h-4)
            & (xx%4==0) & (yy%4==0))
    uv0 = np.stack([xx[keep], yy[keep]], -1)
    uv1 = cv2.perspectiveTransform(np.stack([qx[keep], qy[keep]], -1)[None], homography)[0] if keep.any() else uv0
    keep = (uv1[:, 0]>3)&(uv1[:, 0]<w-4)&(uv1[:, 1]>3)&(uv1[:, 1]<h-4)
    return np.stack([uv0[keep], uv1[keep]], 1).astype(np.float64)


def observed_anchors(images, intrinsics, poses):
    """Triangulate SIFT matches; target views and target GT are not accepted."""
    if images.ndim != 5 or images.shape[1] != 2 or intrinsics.shape[1] != 2 or poses.shape[1] != 2:
        raise ValueError('Metric anchors require exactly two observed images/cameras')
    im = ((images.detach().float().cpu().clamp(-1, 1) + 1) * 127.5).byte().numpy()
    ks = intrinsics.detach().float().cpu().numpy()
    ts = poses.detach().float().cpu().numpy()
    cv2.setNumThreads(1)
    sift = cv2.SIFT_create(nfeatures=3000)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    result = []
    for frames, k, c2w in zip(im, ks, ts):
        empty = dict(pixels=np.empty((0, 2, 2), np.float32), points=np.empty((0, 3), np.float32))
        if not np.isfinite(k).all() or not np.isfinite(c2w).all():
            raise ValueError('Nonfinite observation cameras')
        baseline = np.linalg.norm(c2w[1, :3, 3] - c2w[0, :3, 3])
        if baseline < 1e-4:
            result.append(empty)
            continue
        gray = [cv2.cvtColor(f.transpose(1, 2, 0), cv2.COLOR_RGB2GRAY) for f in frames]
        keypoints, descriptors = zip(*(sift.detectAndCompute(f, None) for f in gray))
        uv = _dense_matches(*gray, k, c2w)
        if all(d is not None and len(d) >= 2 for d in descriptors):
            pairs = matcher.knnMatch(descriptors[0], descriptors[1], k=2)
            reverse = matcher.knnMatch(descriptors[1], descriptors[0], k=2)
            good_reverse = {a.queryIdx:a.trainIdx for pair in reverse if len(pair)==2 for a,b in [pair] if a.distance < .75*b.distance}
            good = [a for pair in pairs if len(pair)==2 for a,b in [pair]
                    if a.distance < .75*b.distance and good_reverse.get(a.trainIdx) == a.queryIdx]
            if good:
                sparse = np.array([[keypoints[0][m.queryIdx].pt, keypoints[1][m.trainIdx].pt] for m in good], np.float64)
                uv = np.concatenate([sparse, uv])
        if len(uv) < 6:
            result.append(empty)
            continue
        w2c = np.linalg.inv(c2w).astype(np.float64)
        cameras = k @ w2c[:, :3]
        homogeneous = cv2.triangulatePoints(cameras[0], cameras[1], uv[:, 0].T, uv[:, 1].T).T
        xyz = homogeneous[:, :3] / np.where(np.abs(homogeneous[:, 3:])>1e-12, homogeneous[:, 3:], np.nan)
        local = np.einsum('vij,nj->nvi', w2c[:, :3, :3], xyz) + w2c[:, :3, 3][None]
        projected = np.einsum('vij,nvj->nvi', k, local)
        projected = projected[..., :2] / projected[..., 2:]
        reprojection = np.linalg.norm(projected-uv, axis=-1).max(1)
        rays = xyz[:, None] - c2w[None, :, :3, 3]
        rays /= np.maximum(np.linalg.norm(rays, axis=-1, keepdims=True), 1e-12)
        angle = np.arccos(np.clip((rays[:, 0]*rays[:, 1]).sum(-1), -1, 1))
        valid = (np.isfinite(xyz).all(-1) & (local[..., 2] > .05).all(-1)
                 & (reprojection < 2.) & (angle > np.deg2rad(.15)))
        result.append(dict(pixels=uv[valid].astype(np.float32), points=xyz[valid].astype(np.float32),
                           candidates=len(uv), baseline=float(baseline),
                           reprojection_median=float(np.median(reprojection)), parallax_median=float(np.rad2deg(np.median(angle)))))
    return result


def _similarity(source, target, weight):
    weight = weight/weight.sum()
    a, b = (weight[:, None]*source).sum(0), (weight[:, None]*target).sum(0)
    x, y = source-a, target-b
    variance = (weight[:, None]*x*x).sum()
    if variance <= 1e-12:
        raise ValueError('Degenerate native geometry')
    u, singular, vt = np.linalg.svd((weight[:, None]*y).T@x)
    sign = np.ones(3); sign[-1] = np.linalg.det(u@vt)
    rotation = (u*sign)@vt
    scale = (singular*sign).sum()/variance
    if not np.isfinite(scale) or scale <= 1e-6:
        raise ValueError('Invalid fitted geometry scale')
    return scale, rotation, b-scale*rotation@a


@torch.no_grad()
def register_observed_geometry(points, anchors):
    """One robust Sim(3) per sample, shared by every output view."""
    if points.ndim != 5 or points.shape[1] < 2 or points.shape[-1] != 3 or len(anchors) != len(points):
        raise ValueError('Expected native world XYZ and two-observation anchors')
    device = points.device
    h, w = points.shape[2:4]
    output = []
    for cloud, anchor in zip(points, anchors):
        uv, target = anchor['pixels'], anchor['points']
        scale, rotation, translation = 1., np.eye(3), np.zeros(3)
        valid, residual = False, None
        if len(target) >= 6:
            grid = torch.as_tensor(uv.transpose(1, 0, 2), device=device).clone()
            grid[..., 0] = 2*(grid[..., 0]+.5)/w-1
            grid[..., 1] = 2*(grid[..., 1]+.5)/h-1
            source = F.grid_sample(cloud[:2].float().permute(0, 3, 1, 2), grid[:, None],
                                   align_corners=False, padding_mode='border')[:, :, 0].permute(0, 2, 1).reshape(-1, 3).cpu().numpy()
            truth = np.tile(target, (2, 1))
            finite = np.isfinite(source).all(1) & np.isfinite(truth).all(1)
            source, truth = source[finite].astype(np.float64), truth[finite].astype(np.float64)
            if len(source) >= 12:
                weight = np.ones(len(source))
                try:
                    for _ in range(8):
                        scale, rotation, translation = _similarity(source, truth, weight)
                        errors = np.linalg.norm(scale*(source@rotation.T)+translation-truth, axis=-1)
                        cutoff = max(.03, 1.5*np.median(errors))
                        weight = np.minimum(1., cutoff/np.maximum(errors, 1e-8))
                    residual = float(np.median(errors))
                    # Reject clouds that cannot explain the calibrated observations.
                    valid = bool(residual < max(.15, .1*np.median(np.linalg.norm(truth, axis=-1))))
                except (ValueError, np.linalg.LinAlgError):
                    valid = False
        if not valid:
            scale, rotation, translation = 1., np.eye(3), np.zeros(3)
        output.append((scale, rotation, translation, valid, len(target), residual))
    return dict(scale=torch.tensor([x[0] for x in output], device=device, dtype=torch.float32),
                rotation=torch.tensor(np.stack([x[1] for x in output]), device=device, dtype=torch.float32),
                translation=torch.tensor(np.stack([x[2] for x in output]), device=device, dtype=torch.float32),
                valid=torch.tensor([x[3] for x in output], device=device),
                matches=[x[4] for x in output], residual_m=[x[5] for x in output])


def transform_points(points, registration):
    return registration['scale'][:, None, None, None, None] * torch.einsum(
        'bij,bvhwj->bvhwi', registration['rotation'], points.float()) + registration['translation'][:, None, None, None]


@torch.no_grad()
def register_first_camera_scale(points, anchors, first_pose):
    """VGGT world is the first camera frame: estimate only its metric unit."""
    h,w=points.shape[2:4];device=points.device
    scales=[];valids=[];spread=[]
    for cloud,anchor,pose in zip(points,anchors,first_pose.float()):
        uv,target=anchor['pixels'],anchor['points']
        scale=1.;valid=False;dispersion=None
        if len(target)>=6:
            grid=torch.as_tensor(uv.transpose(1,0,2),device=device).clone()
            grid[...,0]=2*(grid[...,0]+.5)/w-1;grid[...,1]=2*(grid[...,1]+.5)/h-1
            native=F.grid_sample(cloud[:2].float().permute(0,3,1,2),grid[:,None],align_corners=False)[:,2,0].flatten()
            truth=torch.as_tensor(target,device=device)
            depth=((truth-pose[:3,3])@pose[:3,:3])[:,2].repeat(2)
            good=torch.isfinite(native)&torch.isfinite(depth)&(native>.05)&(depth>.05)
            if int(good.sum())>=12:
                ratios=(depth[good]/native[good]).log()
                median=ratios.median();dispersion=float((ratios-median).abs().median())
                scale=float(median.exp());valid=bool(.02<scale<50 and dispersion<.25)
        scales.append(scale if valid else 1.);valids.append(valid);spread.append(dispersion)
    return dict(scale=torch.tensor(scales,device=device),rotation=first_pose[:,:3,:3].float(),
                translation=first_pose[:,:3,3].float(),valid=torch.tensor(valids,device=device),
                matches=[len(x['points']) for x in anchors],residual_m=spread)


@torch.no_grad()
def photometric_scale(points, images, intrinsics, poses):
    """Refine one scene scale against BOTH observations, never target imagery."""
    if points.shape[1] < 2 or images.shape[1] != 2 or intrinsics.shape[1] != 2 or poses.shape[1] != 2:
        raise ValueError('Photometric scale accepts two observations only')
    b, _, _, H, W = images.shape
    side = 64
    im = F.interpolate(images.flatten(0, 1).float(), (side, side), mode='bilinear', align_corners=False)
    # Zero-mean local descriptors retain edges under moderate exposure changes.
    gray = (im+1).mean(1, keepdim=True)/2
    patches = F.unfold(gray, 3, padding=1).reshape(b, 2, 9, side, side)
    centered = patches-patches.mean(2, keepdim=True)
    descriptors = centered/centered.norm(dim=2, keepdim=True).clamp_min(.01)
    texture = centered.square().mean(2).sqrt()>.02
    cloud = F.interpolate(points[:, :2].permute(0,1,4,2,3).flatten(0,1).float(),
                          (side,side), mode='bilinear',align_corners=False).reshape(b,2,3,side,side)
    k = intrinsics.float().clone(); k[...,0,:]*=side/W;k[...,1,:]*=side/H
    yy,xx=torch.meshgrid(torch.arange(side,device=images.device),torch.arange(side,device=images.device),indexing='ij')
    pix=torch.stack([xx,yy,torch.ones_like(xx)]).float().reshape(3,-1)
    rays=torch.linalg.inv(k)@pix
    origin=poses[:,0,:3,3].float()
    base=torch.einsum('bvij,bvjhw->bvihw',poses[...,:3,:3].float().transpose(-1,-2),cloud-origin[:,None,:,None,None])[:,:,2].flatten(2)
    offset=torch.einsum('bvij,bvj->bvi',poses[...,:3,:3].float().transpose(-1,-2),poses[...,:3,3].float()-origin[:,None])[:,:,2]
    baseline=(poses[:,1,:3,3]-poses[:,0,:3,3]).float().norm(dim=-1)
    scales=[];valids=[];errors=[]
    for sample in range(b):
        def score(candidates):
            all_scores=[];all_valid=[]
            for source,target in [(0,1),(1,0)]:
                depth=candidates[:,None]*base[sample,source][None]-offset[sample,source]
                xyz=rays[sample,source][None]*depth[:,None]
                xyz=poses[sample,source,:3,:3].float()@xyz+poses[sample,source,:3,3].float()[None,:,None]
                xyz=poses[sample,target,:3,:3].float().T@(xyz-poses[sample,target,:3,3].float()[None,:,None])
                uv=k[sample,target]@xyz;z=xyz[:,2]
                x=uv[:,0]/z.clamp_min(1e-6);y=uv[:,1]/z.clamp_min(1e-6)
                good=(depth>.05)&torch.isfinite(depth)&(z>.05)&(x>2)&(x<side-3)&(y>2)&(y<side-3)&texture[sample,source].flatten()[None]
                grid=torch.stack([2*(x+.5)/side-1,2*(y+.5)/side-1],-1)[:,None]
                reference=descriptors[sample,target][None].expand(len(candidates),-1,-1,-1)
                sampled=F.grid_sample(reference,grid,align_corners=False)[:,:,0]
                residual=(1-(sampled*descriptors[sample,source].flatten(1)[None]).sum(1)).clamp(0,2)/2
                # Invalid projections cannot win by providing zero matched pixels.
                residual=residual.masked_fill(~good,.5)
                eligible=texture[sample,source].flatten()
                if int(eligible.sum())<64:
                    all_scores.append(candidates.new_full((len(candidates),),float('inf')))
                    all_valid.append(torch.zeros(len(candidates),dtype=torch.bool,device=candidates.device))
                else:
                    loss=residual[:,eligible].sort(1).values[:,:max(64,int(eligible.sum()*.7))].mean(1)
                    overlap=good.sum(1)/eligible.sum()
                    usable=overlap>.15
                    all_scores.append((loss+.05*(1-overlap)).masked_fill(~usable,float('inf')))
                    all_valid.append(usable)
            scores=torch.stack(all_scores)
            usable=torch.stack(all_valid)
            # Require both directions to support the proposed metric registration.
            return scores.mean(0).masked_fill(~usable.all(0),float('inf'))
        grid=torch.logspace(-1.5,1.5,49,device=images.device)
        loss=score(grid);best=loss.argmin();scale=grid[best]
        for radius in [.12,.04,.012]:
            candidates=scale*torch.exp(torch.linspace(-radius,radius,9,device=images.device))
            losses=score(candidates);best=losses.argmin();scale=candidates[best];error=losses[best]
        valid=bool(baseline[sample]>1e-4 and torch.isfinite(error) and error<.25)
        scales.append(scale if valid else scale.new_tensor(1.));valids.append(valid)
        errors.append(float(error))
    return dict(scale=torch.stack(scales),valid=torch.tensor(valids,device=images.device),error=errors)


@torch.no_grad()
def metric_registration(points, anchors, images, intrinsics, poses):
    """Use calibrated 3D correspondences; explicit prior when unobservable."""
    registration=register_observed_geometry(points,anchors)
    missing=~registration['valid']
    methods=['triangulated_sim3' if bool(v) else 'model_metric_prior' for v in registration['valid']]
    if bool(missing.any()):
        # Do not discard failed samples from evaluation or claim a measured scale.
        prior=points.clone()
        prior[missing]=torch.einsum('bij,bvhwj->bvhwi',poses[missing,0,:3,:3].float(),points[missing].float())+poses[missing,0,:3,3].float()[:,None,None,None]
        photo=photometric_scale(prior[missing],images[missing],intrinsics[missing],poses[missing])
        for slot,idx in enumerate(missing.nonzero(as_tuple=True)[0].tolist()):
            registration['rotation'][idx]=poses[idx,0,:3,:3].float()
            registration['translation'][idx]=poses[idx,0,:3,3].float()
            if bool(photo['valid'][slot]):
                registration['scale'][idx]=photo['scale'][slot]
                registration['valid'][idx]=True
                methods[idx]='bidirectional_photometric_scale'
    registration['method']=methods
    return registration


def transform_extrinsics(extrinsics, registration):
    """Map w2c cameras with the identical world similarity used for XYZ."""
    rotation=extrinsics[...,:3,:3].float()
    center=-torch.einsum('bvji,bvj->bvi',rotation,extrinsics[...,:3,3].float())
    metric_center=registration['scale'][:,None,None]*torch.einsum('bij,bvj->bvi',registration['rotation'],center)+registration['translation'][:,None]
    metric_rotation=rotation@registration['rotation'][:,None].transpose(-1,-2)
    translation=-torch.einsum('bvij,bvj->bvi',metric_rotation,metric_center)
    return torch.cat([metric_rotation,translation[...,None]],-1)
