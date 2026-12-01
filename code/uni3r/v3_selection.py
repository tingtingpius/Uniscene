"""Versioned validation selection; benchmark metrics retain their original units."""
import math

CAMERA_RAYS_CONTRACT = "plucker_c2w_R_times_direction_v2"
SELECTION_CONTRACT = "target_geometry_semantics_rgb_psnr30_ssim_mean_lpips_v2"


def initial_early_state():
    return dict(best_score=-float("inf"), best_miou=-float("inf"), best_flow=float("inf"),
                best_appearance=-float("inf"), significant=-float("inf"), no_improve=0)


def restored_early_state(saved):
    compatible = (saved.get("camera_rays_contract") == CAMERA_RAYS_CONTRACT and
                  saved.get("selection_contract") == SELECTION_CONTRACT)
    if not compatible:
        return initial_early_state(), True
    state = dict(saved["early"])
    if not initial_early_state().keys() <= state.keys():
        raise ValueError("Checkpoint selection state is incomplete")
    return state, False


def validation_score(result):
    geometry = result["target"]["geometry"]["median_aligned"]
    miou = float(result["target"]["semantics"]["mIoU"])
    rgb = result["target_rgb"]
    psnr, ssim, vgg, alex = [float(rgb[k]) for k in ("PSNR", "SSIM", "LPIPS-VGG", "LPIPS-Alex")]
    geometry_semantics = float(geometry["delta_1.25"]) + miou - float(geometry["AbsRel"])
    # PSNR/30 supplies a fixed scale; no clipping or change to reported metrics.
    appearance = (psnr/30.0 + ssim + 1.0 - (vgg+alex)/2.0)/3.0
    if not all(math.isfinite(v) for v in (psnr, ssim, vgg, alex, geometry_semantics, appearance)):
        raise ValueError("Nonfinite validation selection metric")
    return geometry_semantics + appearance, appearance, dict(
        geometry_semantics=geometry_semantics, appearance=appearance,
        psnr_normalized=psnr/30.0, ssim=ssim, lpips_vgg=vgg, lpips_alex=alex)
