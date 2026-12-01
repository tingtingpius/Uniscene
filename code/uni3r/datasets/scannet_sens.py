"""Indexed, on-demand ScanNet .sens + label ZIP loading (no full extraction)."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import mmap
import os
from pathlib import Path
import random
import re
import struct
import zipfile
import zlib

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from uni3r.datasets.semantic_prompt import VALID_CLASS_IDS


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(temporary, path)


def make_split(root, path, seed=0):
    """Freeze an 80/10/10 split by physical scene, never by scan/frame."""
    path = Path(path)
    if path.exists():
        split = json.loads(path.read_text())
        if 'val' not in split:
            # Preserve the already-trained 80% exactly; divide only its untouched holdout.
            groups = sorted({s.split('_')[0] for s in split['test']})
            random.Random(seed + 1).shuffle(groups)
            val = set(groups[:len(groups) // 2])
            heldout = split['test']
            split = dict(version=2, seed=split.get('seed', seed), train=split['train'],
                         val=[s for s in heldout if s.split('_')[0] in val],
                         test=[s for s in heldout if s.split('_')[0] not in val])
            atomic_json(path, split)
    else:
        scans = sorted(p.name for p in Path(root).iterdir()
                       if p.is_dir() and re.fullmatch(r'scene\d+_\d+', p.name))
        groups = sorted({s.split('_')[0] for s in scans})
        if len(groups) < 2:
            raise ValueError('Need at least two physical scenes')
        random.Random(seed).shuffle(groups)
        train = set(groups[:max(1, min(len(groups) - 1, round(len(groups) * .8)))])
        heldout = [s for s in scans if s.split('_')[0] not in train]
        heldout_groups = sorted({s.split('_')[0] for s in heldout})
        random.Random(seed + 1).shuffle(heldout_groups)
        val = set(heldout_groups[:len(heldout_groups) // 2])
        split = dict(version=2, seed=seed,
                     train=[s for s in scans if s.split('_')[0] in train],
                     val=[s for s in heldout if s.split('_')[0] in val],
                     test=[s for s in heldout if s.split('_')[0] not in val])
        atomic_json(path, split)
    parts = [split['train'], split['val'], split['test']]
    groups = [{s.split('_')[0] for s in part} for part in parts]
    if (any(not part or len(part) != len(set(part)) for part in parts)
            or any(groups[i] & groups[j] for i in range(3) for j in range(i + 1, 3))):
        raise ValueError('Empty, duplicate, or leaking scene split')
    for name in sum(parts, []):
        if not re.fullmatch(r'scene\d+_\d+', name):
            raise ValueError(f'Invalid scene name: {name}')
    return split


def label_lut(table):
    # Require the real table: raw ScanNet IDs are NOT NYU40 IDs.
    lut = np.zeros(65536, dtype=np.uint8)
    classes = {v: i + 1 for i, v in enumerate(VALID_CLASS_IDS)}
    with open(table, newline='') as f:
        for row in csv.DictReader(f, delimiter='\t'):
            lut[int(row['id'])] = classes.get(int(row['nyu40id']), 0)
    return lut


def sensor_index(path, cache_dir):
    """Read frame headers, seek over compressed payloads, cache only metadata."""
    path = Path(path)
    stamp = (path.stat().st_size, path.stat().st_mtime_ns)
    cache = Path(cache_dir) / (path.stem + '.npz')
    if cache.exists():
        with np.load(cache, allow_pickle=False) as saved:
            if tuple(saved['stamp']) == stamp:
                return {k: saved[k] for k in saved.files}
    with path.open('rb') as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        position = 0
        version, = struct.unpack_from('<I', data, position); position += 4
        length, = struct.unpack_from('<Q', data, position); position += 8
        if version != 4 or length > 100000:
            raise ValueError(f'Unsupported sensor header: {path}')
        position += length
        out = {}
        for key in ('K_color', 'E_color', 'K_depth', 'E_depth'):
            out[key] = np.frombuffer(data, '<f4', 16, position).copy().reshape(4, 4)
            position += 64
        compression = struct.unpack_from('<ii', data, position); position += 8
        if compression != (2, 1):
            raise ValueError(f'Expected JPEG/zlib sensor data, got {compression}')
        out['dimensions'] = np.array(struct.unpack_from('<IIII', data, position)); position += 16
        out['depth_shift'] = np.array(struct.unpack_from('<f', data, position)[0]); position += 4
        count, = struct.unpack_from('<Q', data, position); position += 8
        offsets = np.empty((count, 3), dtype=np.int64)
        poses = np.empty((count, 4, 4), dtype=np.float32)
        for i in range(count):
            poses[i] = np.frombuffer(data, '<f4', 16, position).reshape(4, 4)
            position += 64
            _, _, nc, nd = struct.unpack_from('<QQQQ', data, position); position += 32
            offsets[i] = (position, nc, nd)
            if position + nc + nd > stamp[0]:
                raise ValueError(f'Truncated frame {i}: {path}')
            position += nc + nd
    out.update(offsets=offsets, poses=poses, stamp=np.array(stamp))
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = str(cache) + f'.tmp.{os.getpid()}'
    with open(tmp_path, 'wb') as f:
        np.savez(f, **out)
    os.replace(tmp_path, cache)
    return out


def register_depth(depth, k_depth, k_color, depth_to_color, resolution):
    """Project native depth to the resized color grid with a nearest-z buffer."""
    y, x = np.nonzero(np.isfinite(depth) & (depth > 0))
    z = depth[y, x]
    xyz = np.stack(((x - k_depth[0, 2]) * z / k_depth[0, 0],
                    (y - k_depth[1, 2]) * z / k_depth[1, 1], z), axis=0)
    xyz = depth_to_color[:3, :3] @ xyz + depth_to_color[:3, 3:4]
    good = np.isfinite(xyz).all(0) & (xyz[2] > 0)
    xyz = xyz[:, good]
    uv = k_color @ xyz
    u, v = np.rint(uv[:2] / uv[2:]).astype(np.int64)
    good = (u >= 0) & (u < resolution) & (v >= 0) & (v < resolution)
    out = np.full(resolution * resolution, np.inf, dtype=np.float32)
    np.minimum.at(out, v[good] * resolution + u[good], xyz[2, good])
    out[~np.isfinite(out)] = 0
    return out.reshape(resolution, resolution)


class ScannetSens(Dataset):
    def __init__(self, root, manifest, split='train', cache_dir='data/sens_index',
                 label_table='configs/scannetv2-labels.combined.tsv',
                 frame_stride=10, frame_gap=20, resolution=256, seed=0,
                 index_workers=8):
        if frame_stride < 1 or frame_gap < 1:
            raise ValueError('frame_stride and frame_gap must be positive')
        self.root = Path(root)
        self.scenes_used = make_split(root, manifest, seed)[split]
        self.lut = label_lut(label_table)
        self.resolution, self.gap, self.seed = resolution, frame_gap, seed
        self.scans, self.entries = [], []
        self._zip_name = None
        self._zip = self._instance_zip = None
        digest = hashlib.sha256(Path(manifest).read_bytes() + Path(label_table).read_bytes())
        def inspect(scene):
            path = self.root / scene / (scene + '.sens')
            labels = self.root / scene / (scene + '_2d-label-filt.zip')
            instances = self.root / scene / (scene + '_2d-instance-filt.zip')
            if not path.is_file() or not labels.is_file() or not instances.is_file():
                return None
            scan = sensor_index(path, cache_dir)
            with zipfile.ZipFile(labels) as z:
                names = {int(Path(n).stem): n for n in z.namelist()
                         if n.endswith('.png') and Path(n).stem.isdigit()}
            with zipfile.ZipFile(instances) as z:
                instance_names = {int(Path(n).stem): n for n in z.namelist()
                                  if n.endswith('.png') and Path(n).stem.isdigit()}
            poses = scan['poses']
            valid = np.isfinite(poses).all(axis=(1, 2))
            # Invalid tracking poses must be removed before any inversion/loss.
            valid &= np.abs(np.linalg.det(np.nan_to_num(poses[:, :3, :3],
                              nan=0, posinf=0, neginf=0)) - 1) < .05
            valid &= np.array([i in names and i in instance_names
                               for i in range(len(poses))])
            centers = np.arange(frame_gap, max(frame_gap, len(poses) - frame_gap))
            centers = centers[valid[centers] & valid[centers - frame_gap]
                              & valid[centers + frame_gap]]
            scan.update(scene=scene, labels=names, instances=instance_names,
                        centers=centers)
            return scan, labels, instances

        skipped = []
        with ThreadPoolExecutor(max_workers=index_workers) as executor:
            inspected = executor.map(inspect, self.scenes_used)
            for scene, result in zip(self.scenes_used, inspected):
                if result is None:
                    skipped.append(scene)
                    continue
                scan, labels, instances = result
                path = self.root / scene / (scene + '.sens')
                centers = scan['centers']
                self.scans.append(scan)
                # One center per bucket each epoch; rotate offsets to cover all frames.
                for start in range(0, len(centers), frame_stride):
                    self.entries.append((len(self.scans) - 1, start,
                                         min(start + frame_stride, len(centers))))
                digest.update(str((scene, scan['stamp'].tolist(), labels.stat().st_size,
                                   labels.stat().st_mtime_ns, instances.stat().st_size,
                                   instances.stat().st_mtime_ns)).encode())
                digest.update(centers.tobytes())
        if not self.entries:
            raise ValueError(f'No valid trios in {split}')
        self.fingerprint = digest.hexdigest()
        self.summary = dict(split=split, scans=len(self.scans),
                            physical_scenes=len({s.split('_')[0] for s in self.scenes_used}),
                            raw_frames=sum(len(s['poses']) for s in self.scans),
                            valid_centers=sum(len(s['centers']) for s in self.scans),
                            trios_per_epoch=len(self), frame_stride=frame_stride,
                            frame_gap=frame_gap, skipped_missing_annotations=skipped,
                            fingerprint=self.fingerprint)

    def __len__(self):
        return len(self.entries)

    def frame_ids(self, index, epoch=0):
        s, begin, end = self.entries[index]
        center = int(self.scans[s]['centers'][begin + (epoch + self.seed + index) % (end - begin)])
        return s, (center - self.gap, center + self.gap, center)

    def __getitem__(self, index):
        epoch, index = index if isinstance(index, tuple) else (0, index)
        s, frames = self.frame_ids(index, epoch)
        scan = self.scans[s]
        scene = scan['scene']
        base = self.root / scene
        if self._zip_name != scene:
            if self._zip is not None:
                self._zip.close()
                self._instance_zip.close()
            self._zip = zipfile.ZipFile(base / (scene + '_2d-label-filt.zip'))
            self._instance_zip = zipfile.ZipFile(
                base / (scene + '_2d-instance-filt.zip'))
            self._zip_name = scene
        cw, ch, dw, dh = scan['dimensions'].tolist()
        k = scan['K_color'][:3, :3].copy()
        k[0] *= self.resolution / cw
        k[1] *= self.resolution / ch
        transform = np.linalg.inv(scan['E_color']) @ scan['E_depth']
        imgs, depths, labels, instances = [], [], [], []
        with (base / (scene + '.sens')).open('rb') as f:
            for frame in frames:
                offset, nc, nd = map(int, scan['offsets'][frame])
                f.seek(offset)
                rgb = cv2.imdecode(np.frombuffer(f.read(nc), np.uint8), cv2.IMREAD_COLOR)
                depth = np.frombuffer(zlib.decompress(f.read(nd)), '<u2').reshape(dh, dw)
                lab = cv2.imdecode(np.frombuffer(self._zip.read(scan['labels'][frame]), np.uint8),
                                   cv2.IMREAD_UNCHANGED)
                ins = cv2.imdecode(np.frombuffer(
                    self._instance_zip.read(scan['instances'][frame]), np.uint8),
                    cv2.IMREAD_UNCHANGED)
                if rgb is None or lab is None or ins is None or lab.ndim != 2 or ins.ndim != 2:
                    raise ValueError(f'Unreadable RGB/label: {scene}/{frame}')
                rgb = cv2.resize(rgb, (self.resolution, self.resolution), interpolation=cv2.INTER_AREA)
                imgs.append((rgb[:, :, ::-1].astype(np.float32) / 127.5 - 1).transpose(2, 0, 1))
                depths.append(register_depth(depth.astype(np.float32) / scan['depth_shift'],
                              scan['K_depth'][:3, :3], k, transform, self.resolution))
                lab = cv2.resize(lab, (self.resolution, self.resolution), interpolation=cv2.INTER_NEAREST)
                labels.append(self.lut[lab])
                instances.append(cv2.resize(ins, (self.resolution, self.resolution),
                                            interpolation=cv2.INTER_NEAREST))
        poses = scan['poses'][list(frames)] @ scan['E_color']
        poses = np.linalg.inv(poses[0]) @ poses
        depth = torch.from_numpy(np.stack(depths))
        return dict(imgs=torch.from_numpy(np.stack(imgs)), depth=depth,
                    labelmap=torch.from_numpy(np.stack(labels)), valid_mask=depth > 0,
                    instance_map=torch.from_numpy(np.stack(instances).astype(np.int32)),
                    intrinsics=np.stack([k] * 3), extrinsics=poses.astype(np.float32))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='/data/scannet_scenes')
    parser.add_argument('--manifest', default='configs/scannet_scenes_split.json')
    parser.add_argument('--cache-dir', default='data/sens_index')
    args = parser.parse_args()
    for split in ('train', 'test'):
        dataset = ScannetSens(args.root, args.manifest, split, args.cache_dir)
        print(json.dumps(dataset.summary), flush=True)
