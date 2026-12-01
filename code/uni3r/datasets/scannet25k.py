"""ScannetFrames25k —— 直接读官方 ``scannet_frames_25k`` 原始布局的现转 dataloader。

官方帧集布局(与 ``data/scannet_processed`` 不同,因此**不继承** ``Scannet``,而是
按同一下游协议现转输出 sample dict):
    /data/scannet_frames_25k/scannet_frames_25k/<scene>/
        color/  {i:06d}.jpg    1296x968  (官方原始 RGB)
        depth/  {i:06d}.png    640x480   uint16 mm(相机 depth intrinsics)
        label/  {i:06d}.png    1296x968  uint8 **nyu40id**(0=void)
        instance/...
        pose/   {i:06d}.txt    4x4 camera-to-world(米)
        intrinsics_color.txt   4x4 @1296x968(仅用于参考)
        intrinsics_depth.txt   4x4 @640x480(depth 相机,与本 loader 使用一致)

输出(与 precompute 消费协议一致):
    imgs        [F,3,256,256] float32 [-1,1](ImgNorm: x/127.5-1)
    depth       [F,256,256]   float32 米(depth>0 = 有效;仅 viz/掩码用)
    labelmap    [F,256,256]   uint8  0..20(nyu40id -> ScanNet20 类索引,0=void)
    valid_mask  [F,256,256]   bool   depth 有效(>0 且 finite)
    intrinsics  [F,3,3]       float32 @256(depth intrinsics 缩放到 256)
    extrinsics  [F,4,4]       float32 c2w,相对首帧归一化，平移保持米制
    text_prompt str
    meta        dict(scene, ctx_idx0, ctx_idx1, tgt_idx, basenames, idx)

对齐策略:color/label 下采样到 640x480(最近邻,label 保持整数 id),与原生 depth
和 depth intrinsics 同格;再用统一中心 resize 到 resolution(默认 256)并把 K 按
比例缩放(不裁剪,避免复杂 K 变换)。
"""
from __future__ import annotations

import os
import os.path as osp
import itertools

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from uni3r.datasets.semantic_prompt import (
    SCANNET20_NAMES, build_class_prompt, VALID_CLASS_IDS,
)

# nyu40id(25k label 像素值)-> ScanNet20 类索引(1..20,0=void)
_NYU40_TO_CLASS = {nyu40: i + 1 for i, nyu40 in enumerate(VALID_CLASS_IDS)}
_NYU40_TO_CLASS[0] = 0


class ScannetFrames25k(Dataset):
    """官方 scannet_frames_25k 现转 dataset。

    Args:
        root: ``.../scannet_frames_25k`` 的**内层**目录(含 scene 子目录)。
        scene_names: 限定 scene 子集(None = 全部,按名排序)。
        num_scenes: 取前 N 个 scene(int,None=全部)——小规模打通用。
        trio_per_scene: 每 scene 采样的 trio 数上限(None=所有合法 gap 对)。
        frame_gaps: 允许的 ctx 帧间隔(帧名步长=100 → 间隔按帧计数)。
        resolution: 输出边长(默认 256)。
        seed: scene 内 trio 采样随机种子。
    """

    def __init__(self, root: str, scene_names=None, num_scenes=None,
                 trio_per_scene: int = 4, frame_gaps=(2, 4),
                 resolution: int = 256, seed: int = 0):
        super().__init__()
        self.root = root
        self.resolution = resolution
        self.rng = np.random.default_rng(seed)

        all_scenes = sorted(
            d for d in os.listdir(root)
            if osp.isdir(osp.join(root, d)) and d.startswith('scene'))
        if scene_names is not None:
            all_scenes = [s for s in all_scenes if s in set(scene_names)]
        if num_scenes is not None:
            all_scenes = all_scenes[:num_scenes]

        # 每 scene:建 (scene, ctx0帧名, ctx1帧名, tgt帧名) 条目;目标 = 中点帧
        self.entries = []
        for sc in all_scenes:
            colordir = osp.join(root, sc, 'color')
            frames = sorted(f for f in os.listdir(colordir) if f.endswith('.jpg'))
            if len(frames) < 3:
                continue
            idx = list(range(len(frames)))
            pairs = [(i, j) for i, j in itertools.combinations(idx, 2)
                     if 0 < abs(i - j) <= max(frame_gaps)
                     and abs(i - j) % frame_gaps[0] == 0
                     and (i + j) % 2 == 0]   # 中点取整数帧
            if not pairs:
                continue
            if trio_per_scene is not None:
                r = self.rng
                pairs = [pairs[k] for k in r.choice(
                    len(pairs), size=min(trio_per_scene, len(pairs)),
                    replace=False)]
            for i, j in pairs:
                mid = (i + j) // 2
                self.entries.append(
                    (sc, frames[i], frames[j], frames[mid], i, j, mid))
        self.scenes_used = sorted({e[0] for e in self.entries})

    def __len__(self):
        return len(self.entries)

    # ------------------------------------------------------------------ #
    @staticmethod
    def _read_pose(path):
        """pose.txt 4x4 camera-to-world(最后一行 0 0 0 1)。"""
        m = np.loadtxt(path)
        return np.asarray(m, dtype=np.float32).reshape(4, 4)

    @staticmethod
    def _read_intrinsics_depth(path):
        """intrinsics_depth.txt -> 3x3 @640x480(fx fy cx cy)。"""
        m = np.loadtxt(path)
        return np.asarray(m, dtype=np.float32).reshape(4, 4)[:3, :3]

    @staticmethod
    def _normalize_poses(pivotal_pose, poses):
        inv = np.linalg.inv(pivotal_pose)
        return (np.eye(4, dtype=np.float32) @ inv) @ poses

    def __getitem__(self, idx):
        scene, fa, fb, fm, ia, ib, im = self.entries[idx]
        base = osp.join(self.root, scene)
        res = self.resolution
        color_w, color_h = 1296, 968
        K = np.loadtxt(osp.join(base, 'intrinsics_color.txt')) \
            .astype(np.float32).reshape(4, 4)[:3, :3]
        K[0, :] *= res / float(color_w)
        K[1, :] *= res / float(color_h)
        K[2, 2] = 1.0

        imgs, depths, labels, valids, poses, basenames = [], [], [], [], [], []
        for fname in (fa, fb, fm):
            stem = fname.split('.')[0]
            basenames.append(stem)
            # RGB/label share the color camera. Resize both directly and scale
            # fx/cx and fy/cy independently above; the old 640x640 intermediate
            # distorted the image and produced inconsistent intrinsics.
            bgr = cv2.imread(osp.join(base, 'color', fname),
                             cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(osp.join(base, 'color', fname))
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            rgb = cv2.resize(rgb, (res, res), interpolation=cv2.INTER_AREA)
            imgs.append((rgb.astype(np.float32) / 127.5 - 1.0)
                        .transpose(2, 0, 1))                 # [3,res,res] [-1,1]
            # --- depth:640x480 uint16 mm -> 米 -> resize res(area 对深度取整保真差,仅辅助)
            dep = cv2.imread(osp.join(base, 'depth',
                                      f'{stem}.png'), cv2.IMREAD_UNCHANGED)
            if dep is None:
                raise FileNotFoundError(osp.join(base, 'depth', f'{stem}.png'))
            dep = dep.astype(np.float32) / 1000.0            # m
            dep = cv2.resize(dep, (res, res),
                             interpolation=cv2.INTER_NEAREST)
            depths.append(dep)
            # --- label:1296x968 nyu40id -> resize 640 -> resize res(nearest 保 id)
            lab = cv2.imread(osp.join(base, 'label',
                                      f'{stem}.png'), cv2.IMREAD_UNCHANGED)
            if lab is None:
                raise FileNotFoundError(osp.join(base, 'label', f'{stem}.png'))
            lab = cv2.resize(lab, (res, res),
                             interpolation=cv2.INTER_NEAREST)
            cls = np.zeros_like(lab, dtype=np.uint8)
            for nyu, c in _NYU40_TO_CLASS.items():
                if c:
                    cls[lab == nyu] = c
            labels.append(cls)
            # --- 有效掩码(depth>0)
            valids.append((dep > 0) & np.isfinite(dep))
            # --- pose: 4x4 c2w
            poses.append(self._read_pose(osp.join(base, 'pose',
                                                  f'{stem}.txt')))

        # Use first-camera coordinates; depth and translation both remain in meters.
        extrinsics = []
        inv0 = np.linalg.inv(poses[0])
        for p in poses:
            e = (np.eye(4, dtype=np.float32) @ inv0) @ p
            extrinsics.append(e)

        classes_present = sorted({int(x) for x in np.unique(labels[-1])} - {0})
        names = [SCANNET20_NAMES[i - 1] for i in classes_present]

        return dict(
            imgs=torch.from_numpy(np.stack(imgs)).float(),       # [3,3,res,res]
            depth=torch.from_numpy(np.stack(depths)).float(),
            labelmap=torch.from_numpy(np.stack(labels)).to(torch.uint8),
            valid_mask=torch.from_numpy(np.stack(valids)).bool(),
            intrinsics=np.stack([K] * 3).astype(np.float32),     # [3,3,3] @res
            extrinsics=np.stack(extrinsics).astype(np.float32),  # [3,4,4]
            text_prompt=build_class_prompt(names),
            meta=dict(scene=scene, ctx_idx0=int(ia), ctx_idx1=int(ib),
                      tgt_idx=int(im), basenames=basenames, idx=int(idx)),
        )

    def __repr__(self):
        return (f'ScannetFrames25k(scenes={len(self.scenes_used)}, '
                f'entries={len(self)})')


def _smoke():
    """Quick self-check: print 2 samples' shapes / ranges."""
    import glob
    roots = [p for p in glob.glob('/data/scannet_frames_25k/*/')
             if 'scene' not in p]
    # probe actual root layout
    cand = '/data/scannet_frames_25k/scannet_frames_25k'
    if not osp.isdir(cand):
        # find inner scene dir
        hits = glob.glob('/data/scannet_frames_25k/**/scene0000_00',
                         recursive=True)
        cand = osp.dirname(hits[0]) if hits else cand
    print('root =', cand)
    ds = ScannetFrames25k(root=cand, num_scenes=3, trio_per_scene=2, seed=0)
    print(repr(ds))
    for i in range(min(2, len(ds))):
        s = ds[i]
        for k in ('imgs', 'depth', 'labelmap', 'valid_mask'):
            t = s[k]
            print(f'[{i}] {k}', tuple(t.shape), t.dtype,
                  (round(float(t.min()), 3), round(float(t.max()), 3)))
        print('  intrinsics[0,0,0]=', round(float(s['intrinsics'][0, 0, 0]), 1),
              '(expect ~500*256/640)')
        print('  extr finite', bool(np.isfinite(s['extrinsics']).all()),
              'row3', s['extrinsics'][0][3].tolist())
        print('  classes', sorted({int(x) for x in
                                   np.unique(s['labelmap'].numpy())} - {0}))
        print('  text', s['text_prompt'])


if __name__ == '__main__':
    _smoke()
