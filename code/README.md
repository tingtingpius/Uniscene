# UniScene

Research implementation for joint appearance, relative-depth, and semantic generation from sparse calibrated views.

## Installation

Use Python 3.10 or later with a compatible CUDA-enabled PyTorch installation. Install the project dependencies:

```bash
pip install -r requirements.txt
```

Pretrained Wan, VAE, text/image encoders, and DINOv3 weights must be obtained separately under their respective licenses. DINOv3 is loaded through timm. Place pretrained files in `checkpoints/` or supply their paths explicitly.

## Data

Prepare ScanNet RGB-D sequences and semantic labels. Dataset splits and the ScanNet20 label mapping are provided in `configs/`.

The main entry points accept these environment variables as defaults:

| Variable | Resource |
| --- | --- |
| `SCANNET_ROOT` | ScanNet scan directory |
| `UNISCENE_INDEX_DIR` | Dataset index cache |
| `WAN_CKPT_DIR` | Wan I2V checkpoint directory |
| `WAN_VAE_PATH` | Wan VAE checkpoint |

Command-line arguments override these defaults. Run commands from this directory.

## Training

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/train_v3.sh \
  --data-root data/scannet/scans \
  --index-dir cache/sens_index_full \
  --wan-ckpt checkpoints/Wan2.1-I2V-14B-480P \
  --vae-ckpt checkpoints/wan/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth \
  --output-dir runs/uniscene \
  --batch-size 1
```

Use `--resume` with the checkpoint and its distributed shards to continue an existing run. Use `--init-from` to initialize model parameters for a new run.

## Evaluation

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python -m torch.distributed.run \
  --standalone --nproc_per_node=4 scripts/eval_v3.py \
  --data-root data/scannet/scans \
  --index-dir cache/sens_index_full \
  --wan-ckpt checkpoints/Wan2.1-I2V-14B-480P \
  --vae-ckpt checkpoints/wan/Wan2.1-T2V-1.3B/Wan2.1_VAE.pth \
  --resume runs/uniscene/v3-last.pt \
  --output-dir outputs/evaluation
```

Depth metrics use per-view median alignment. Point-cloud metrics use a shared observation-derived evaluation scale. Semantic labels are decoded from the generated color palette.

Baseline tools can require additional repositories and pretrained models under `external/` and `checkpoints/`.

## License

See `LICENSE` and the licenses included in `submodules/`.
