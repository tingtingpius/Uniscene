"""Small CPU checks for raw labels, depth projection, and exact mid-epoch resume."""
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import zipfile
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import torch
from uni3r.datasets.scannet_sens import ScannetSens, make_split, register_depth
from uni3r.unified_scene_latent import UnifiedSceneAutoencoder
from scripts import train_unified_scene as trainer


def sensor_fixture(root, name):
    base = root / name
    base.mkdir()
    identity = np.eye(4, dtype='<f4')
    rgb = cv2.imencode('.jpg', np.full((8, 8, 3), 100, np.uint8))[1].tobytes()
    depth = zlib.compress(np.full((8, 8), 2000, dtype='<u2').tobytes())
    with (base / (name + '.sens')).open('wb') as f:
        f.write(struct.pack('<IQ', 4, 1) + b'x')
        f.write(identity.tobytes() * 4)
        f.write(struct.pack('<iiIIIIfQ', 2, 1, 8, 8, 8, 8, 1000., 12))
        for i in range(12):
            pose = identity.copy()
            pose[0, 3] = i * .1
            if i == 5:
                pose[0, 0] = np.nan
            f.write(pose.tobytes() + struct.pack('<QQQQ', i, i, len(rgb), len(depth)))
            f.write(rgb + depth)
    label = cv2.imencode('.png', np.full((8, 8), 2, np.uint16))[1].tobytes()
    with zipfile.ZipFile(base / (name + '_2d-label-filt.zip'), 'w') as z:
        for i in range(12):
            z.writestr(f'label-filt/{i}.png', label)


class TinyDataset:
    fingerprint = 'synthetic-v1'
    entries = list(range(7))
    summary = {'synthetic': True}

    def __init__(self, *args, **kwargs):
        pass

    def __len__(self):
        return len(self.entries)

    def __getitem__(self, item):
        epoch, index = item if isinstance(item, tuple) else (0, item)
        return dict(imgs=torch.full((3, 3, 16, 16), (index + epoch) / 20.),
                    depth=torch.ones(3, 16, 16), labelmap=torch.ones(3, 16, 16, dtype=torch.uint8),
                    valid_mask=torch.ones(3, 16, 16, dtype=torch.bool),
                    intrinsics=np.tile(np.eye(3, dtype=np.float32), (3, 1, 1)),
                    extrinsics=np.tile(np.eye(4, dtype=np.float32), (3, 1, 1)))


class TinyEncoder(torch.nn.Module):
    def forward(self, imgs, intrinsics):
        return imgs.mean(2, keepdim=True).expand(-1, -1, 256, -1, -1).contiguous()


def equal_state(a, b):
    if torch.is_tensor(a):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            equal_state(a[k], b[k])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            equal_state(x, y)
    else:
        assert a == b


def main():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        raw = root / 'raw'
        raw.mkdir()
        for name in ['scene0000_00', 'scene0000_01',
                     *[f'scene{i:04d}_00' for i in range(1, 10)]]:
            sensor_fixture(raw, name)
        table = root / 'labels.tsv'
        table.write_text('id\tnyu40id\n1\t1\n2\t5\n')
        manifest = root / 'split.json'
        split = make_split(raw, manifest)
        assert not ({s.split('_')[0] for s in split['train']}
                    & {s.split('_')[0] for s in split['test']})
        assert split['val'] and split['test']
        legacy_train = split['train']
        manifest.write_text(json.dumps(dict(version=1, seed=0, train=split['train'],
                                             test=split['val'] + split['test'])))
        split = make_split(raw, manifest)
        assert split['train'] == legacy_train and split['val'] and split['test']
        ds = ScannetSens(raw, manifest, cache_dir=root / 'index', label_table=table,
                         frame_stride=2, frame_gap=1, resolution=8)
        first = ds[0]
        assert set(first['labelmap'].unique().tolist()) == {5}, 'raw ID 2 is chair, not floor'
        assert torch.all(first['depth'] == 2)
        assert np.allclose(first['extrinsics'][0], np.eye(4))
        assert np.isfinite(first['extrinsics']).all()
        assert any(ds.frame_ids(i, 0) != ds.frame_ids(i, 1) for i in range(len(ds)))
        assert all(5 not in ds.frame_ids(i, e)[1] for i in range(len(ds)) for e in range(2))
        cached = ScannetSens(raw, manifest, cache_dir=root / 'index', label_table=table,
                             frame_stride=2, frame_gap=1, resolution=8)
        assert ds.fingerprint == cached.fingerprint
        transform = np.eye(4, dtype=np.float32)
        transform[2, 3] = 1
        out = register_depth(np.full((2, 2), 2., np.float32), np.eye(3), np.eye(3), transform, 2)
        assert out[0, 0] == 3

        sampler = torch.utils.data.DistributedSampler(TinyDataset(), num_replicas=1, rank=0, seed=0)
        sampler.set_epoch(2)
        complete = list(trainer.EpochBatches(sampler, 1, 2, 0, 7))
        resumed = list(trainer.EpochBatches(sampler, 1, 2, 3, 7))
        assert complete[3:] == resumed
        trainer.ScannetSens = TinyDataset
        trainer.load_scene_encoder = lambda *a, **kw: TinyEncoder()
        init = root / 'init.pt'
        torch.save(dict(model=UnifiedSceneAutoencoder().state_dict(), config={},
                        coordinate_system='first_camera_metric'), init)

        def run(output, extra):
            sys.argv = ['test', '--device', 'cpu', '--workers', '0', '--epochs', '2',
                        '--steps-per-epoch', '3', '--log-every', '1',
                        '--output-dir', str(output), *extra]
            trainer.main()

        run(root / 'full', ['--init-checkpoint', str(init)])
        run(root / 'resumed', ['--init-checkpoint', str(init), '--stop-after', '2'])
        checkpoint = root / 'resumed' / 'checkpoint-last.pt'
        run(root / 'resumed', ['--resume', str(checkpoint)])
        a = torch.load(root / 'full' / 'checkpoint-last.pt', map_location='cpu')
        b = torch.load(checkpoint, map_location='cpu')
        assert a['global_step'] == b['global_step'] == 6
        equal_state(a['model'], b['model'])
        equal_state(a['optimizer'], b['optimizer'])
        equal_state(a['plan'], b['plan'])
        assert b['epoch'] == 2 and b['step_in_epoch'] == 0
        assert len(list((root / 'resumed').glob('checkpoint-step-*.pt'))) == 6
        try:
            sys.argv = ['test', '--device', 'cpu', '--epochs', '3', '--steps-per-epoch', '3',
                        '--output-dir', str(root / 'resumed'), '--resume', str(checkpoint)]
            trainer.main()
        except ValueError as e:
            assert 'Resume may only migrate' in str(e)
        else:
            raise AssertionError('Changed resume plan was accepted')

        sys.argv = ['test', '--device', 'cpu', '--workers', '0', '--epochs', '5',
                    '--steps-per-epoch', '1', '--log-every', '1', '--min-epochs', '1',
                    '--val-every', '1', '--lr-patience', '2', '--early-stop-patience', '4',
                    '--min-delta', '100', '--output-dir', str(root / 'early'),
                    '--init-checkpoint', str(init)]
        trainer.main()
        stopped = torch.load(root / 'early' / 'checkpoint-last.pt', map_location='cpu')
        assert stopped['epoch'] == 5 and stopped['early_stopping']['no_improve'] == 4
        assert stopped['optimizer']['param_groups'][0]['lr'] == 1e-4
        for name in ('absrel', 'miou', 'score'):
            assert (root / 'early' / f'checkpoint-best-{name}.pt').is_file()
        ds._zip.close()
    print('PASS: raw labels, depth registration, split isolation, epoch sampling, '
          'cache reload, exact model/optimizer resume and incompatible-plan rejection')


if __name__ == '__main__':
    main()
