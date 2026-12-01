# UniScene

**A Unified Generative Scene Model for Jointly Predicting Appearance, Geometry, and Semantics from Sparse Views**

[Project page](https://tingtingpius.github.io/Uniscene/) · [Research code](code/)

UniScene jointly predicts novel-view RGB, relative depth, and semantic maps from sparse calibrated observations. A pretrained video diffusion model denoises the modalities on a shared latent canvas, conditioned on observed image features and camera rays.

## Repository structure

- `code/uni3r/` — model, data loading, training objectives, and inference.
- `code/scripts/` — training, evaluation, and visualization tools.
- `code/configs/` — dataset splits and evaluation configurations.
- `code/submodules/` — dependency source and associated licenses.
- `docs/` — project website, published with GitHub Pages.

See [code/README.md](code/README.md) for installation and usage.

## Website

Preview the project page locally:

```bash
python -m http.server 8080 --directory docs
```

Publication links and citation information are configured in `docs/assets/config.js`.

## Acknowledgments

This project builds on Wan, DINOv3, Uni3R, VGGT, DUSt3R, and LSeg. Existing copyright notices and third-party licenses are included with their source.
