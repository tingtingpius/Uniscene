"""Run meaningful CPU checks: python check_vggt_geometry_readout.py."""

import json
import math

import torch

from vggt_geometry_readout import VGGTGeometryReadout, geometry_readout_loss


def assert_close(actual, expected, atol=1e-6, rtol=1e-6):
    expected = torch.as_tensor(expected, dtype=actual.dtype, device=actual.device)
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)


def check_initial_identity_and_invalid_native():
    original_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        model = VGGTGeometryReadout(in_channels=4, hidden_channels=16)
    finally:
        torch.set_default_dtype(original_dtype)
    assert all(p.dtype == torch.float32 for p in model.parameters())
    assert model.decoder_config == {
        "in_channels": 4, "hidden_channels": 16, "delta_bound": 1.38629436112,
    }
    features = torch.randn(2, 4, 7, 9)
    native = torch.randn(2, 7, 9).exp()
    result = model(features, native)
    assert result.shape == native.shape
    assert torch.equal(result, native), "Zero correction must preserve native depth exactly."
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        autocast_result = model(features, native)
    assert autocast_result.dtype == torch.float32
    assert torch.equal(autocast_result, native)

    invalid = native.clone()
    invalid.flatten()[:4] = torch.tensor([0.0, -1.0, float("nan"), float("inf")])
    mask = torch.isfinite(invalid) & (invalid > 0)
    result = model(features, invalid)
    assert torch.isfinite(result).all()
    assert torch.equal(result[mask], invalid[mask])
    assert torch.count_nonzero(result[~mask]) == 0
    for bias, ratio in ((100.0, 4.0), (-100.0, 0.25)):
        with torch.no_grad():
            model.log_depth_delta.bias.fill_(bias)
        result = model(features, invalid)
        assert_close(result[mask], invalid[mask] * ratio)
        assert torch.count_nonzero(result[~mask]) == 0
    bad_features = features.clone()
    bad_features[0, 0, 0, 0] = float("nan")
    try:
        model(bad_features, native)
    except ValueError:
        pass
    else:
        raise AssertionError("Nonfinite features must be rejected.")


def check_two_training_steps():
    model = VGGTGeometryReadout(in_channels=4, hidden_channels=16)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    features = torch.randn(4, 4, 7, 9)
    native = torch.rand(4, 7, 9) + 0.5
    target = (native * (0.3 * features[:, 0] - 0.1 * features[:, 1]).exp()).reshape(2, 2, 7, 9)
    valid = torch.ones_like(target, dtype=torch.bool)
    adapter_before = model.adapter[0].weight.detach().clone()
    output_before = model.log_depth_delta.weight.detach().clone()
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        prediction = model(features, native).reshape_as(target)
        loss, details = geometry_readout_loss(prediction, target, valid)
        assert torch.isfinite(loss) and loss > 0
        assert details["valid_pixels"] == target.numel()
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        adapter_gradient = model.adapter[0].weight.grad
        if step == 0:
            assert torch.count_nonzero(adapter_gradient) == 0
            assert model.log_depth_delta.weight.grad.abs().sum() > 0
        else:
            assert adapter_gradient.abs().sum() > 0
        optimizer.step()
    assert not torch.equal(model.adapter[0].weight, adapter_before)
    assert not torch.equal(model.log_depth_delta.weight, output_before)
    prediction = model(features, native)
    assert prediction.shape == native.shape
    assert torch.isfinite(prediction).all() and (prediction > 0).all()
    assert not torch.equal(prediction, native)


def check_invalid_gt_and_target_sensitivity():
    prediction = torch.linspace(0.5, 3.0, 24).reshape(2, 2, 2, 3).requires_grad_()
    target = prediction.detach() * 1.7
    valid = torch.ones_like(target, dtype=torch.bool)
    valid.flatten()[0] = False
    target.flatten()[1:5] = torch.tensor([float("nan"), float("inf"), -1.0, 0.0])
    loss, details = geometry_readout_loss(prediction, target, valid)
    effective_mask = valid & torch.isfinite(target) & (target > 0)
    replacement_target = torch.where(effective_mask, target, 12345.0)
    reference, reference_details = geometry_readout_loss(prediction, replacement_target, effective_mask)
    assert_close(loss, reference)
    assert_close(details["scale"], reference_details["scale"])
    assert details["valid_pixels"] == effective_mask.sum()
    loss.backward()
    assert torch.isfinite(prediction.grad).all()
    assert torch.count_nonzero(prediction.grad[~effective_mask]) == 0

    prediction = torch.ones(1, 2, 2, 3)
    target = torch.full_like(prediction, 2.0)
    valid = torch.ones_like(target, dtype=torch.bool)
    unchanged, _ = geometry_readout_loss(prediction, target, valid)
    target[0, 0, 0, 0] = 5.0
    changed, _ = geometry_readout_loss(prediction, target, valid)
    assert_close(unchanged, 0.0)
    assert changed > unchanged + 0.01


def check_pooled_scale_contract():
    prediction = torch.tensor([1.0, 2.0, 100.0, 200.0, 300.0, 400.0]).reshape(1, 2, 1, 3)
    target = torch.tensor([10.0, 20.0, 30.0, 40.0, 50.0, 60.0]).reshape_as(prediction)
    valid = torch.ones_like(target, dtype=torch.bool)
    loss, details = geometry_readout_loss(prediction, target, valid)
    assert_close(details["scale"], [0.3])
    rescaled_loss, rescaled_details = geometry_readout_loss(prediction * 7.0, target, valid)
    assert_close(rescaled_loss, loss)
    assert_close(rescaled_details["abs_rel"], details["abs_rel"])
    assert_close(rescaled_details["log_gradient"], details["log_gradient"])
    assert_close(rescaled_details["scale"] * 7.0, details["scale"])
    assert not details["scale"].requires_grad

    prediction = torch.ones(1, 2, 2, 3)
    target = torch.ones_like(prediction)
    target[:, 0] *= 2.0
    target[:, 1] *= 4.0
    loss, details = geometry_readout_loss(prediction, target, torch.ones_like(target, dtype=torch.bool))
    assert_close(details["scale"], [2.0])
    assert_close(details["abs_rel"], 0.25)
    assert_close(details["log_gradient"], 0.0)
    assert_close(loss, 0.25)


def check_invalid_predictions_stay_in_denominator():
    prediction = torch.ones(1, 2, 2, 3)
    prediction.flatten()[:4] = torch.tensor([0.0, -1.0, float("nan"), float("inf")])
    prediction.requires_grad_()
    target = torch.ones_like(prediction)
    loss, details = geometry_readout_loss(prediction, target, torch.ones_like(target, dtype=torch.bool))
    assert torch.isfinite(loss)
    assert_close(details["abs_rel"], 4.0 / 12.0)
    assert details["valid_pixels"] == 12
    assert details["fit_pixels"] == 8
    assert details["invalid_pred_pixels"] == 4
    loss.backward()
    assert torch.isfinite(prediction.grad).all()

    prediction = torch.full((1, 2, 2, 3), float("nan"), requires_grad=True)
    loss, details = geometry_readout_loss(prediction, target, torch.ones_like(target, dtype=torch.bool))
    assert_close(details["abs_rel"], 1.0)
    assert_close(details["scale"], [1.0])
    assert details["fit_pixels"] == 0
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(prediction.grad).all()


def check_all_void_and_mixed_batches():
    prediction = torch.randn(2, 2, 2, 3, requires_grad=True)
    target = torch.full_like(prediction, float("nan"))
    loss, details = geometry_readout_loss(prediction, target, torch.ones_like(target, dtype=torch.bool))
    assert_close(loss, 0.0)
    assert loss.requires_grad
    assert details["valid_pixels"] == 0 and details["valid_samples"] == 0
    assert details["adjacent_pairs"] == 0
    loss.backward()
    assert torch.count_nonzero(prediction.grad) == 0

    prediction = torch.linspace(0.5, 3.0, 12).reshape(1, 2, 2, 3)
    target = prediction * 1.2
    target[0, 0, 0, 0] *= 2.0
    valid = torch.ones_like(target, dtype=torch.bool)
    reference, reference_details = geometry_readout_loss(prediction, target, valid)
    mixed, mixed_details = geometry_readout_loss(
        torch.cat((prediction, torch.full_like(prediction, float("nan")))),
        torch.cat((target, torch.full_like(target, float("nan")))),
        torch.cat((valid, torch.zeros_like(valid))),
    )
    assert_close(mixed, reference)
    assert mixed_details["valid_samples"] == 1
    assert_close(mixed_details["scale"][:1], reference_details["scale"])


def check_only_valid_adjacency_is_used():
    prediction = torch.ones(1, 2, 1, 3)
    prediction[0, 0, 0] = torch.tensor([1.0, 100.0, 2.0])
    target = torch.ones_like(prediction)
    valid = torch.zeros_like(target, dtype=torch.bool)
    valid[0, 0, 0, [0, 2]] = True
    _, details = geometry_readout_loss(prediction, target, valid)
    assert_close(details["log_gradient"], 0.0)
    prediction[0, 0, 0] = torch.tensor([1.0, 2.0, 100.0])
    valid[0, 0, 0] = torch.tensor([True, True, False])
    _, details = geometry_readout_loss(prediction, target, valid)
    assert_close(details["log_gradient"], math.log(2.0))


def check_microbatch_loss_and_gradient_equivalence():
    initial = torch.linspace(0.5, 4.0, 96).reshape(4, 2, 3, 4)
    perturbation = torch.arange(96).reshape_as(initial).float().sin() * 0.3
    target = initial * perturbation.exp()
    valid = torch.zeros_like(target, dtype=torch.bool)
    valid[0] = True
    valid[1, 0, 0, :2] = True
    valid[1, 1, 1:, 2] = True
    valid[2, 0, 0, 0] = True
    full_prediction = initial.clone().requires_grad_()
    full_loss, full_details = geometry_readout_loss(full_prediction, target, valid)
    assert full_details["abs_rel_term"].requires_grad
    assert full_details["log_gradient_term"].requires_grad
    full_loss.backward()

    micro_prediction = initial.clone().requires_grad_()
    combined = micro_prediction.mul(0).sum()
    for sample in range(initial.shape[0]):
        _, details = geometry_readout_loss(
            micro_prediction[sample:sample + 1],
            target[sample:sample + 1],
            valid[sample:sample + 1],
        )
        combined = combined + (
            details["abs_rel_term"] * details["valid_pixels"]
            / full_details["valid_pixels"]
        )
        combined = combined + 0.1 * (
            details["log_gradient_term"] * details["adjacent_pairs"]
            / full_details["adjacent_pairs"]
        )
    combined.backward()
    assert_close(combined.detach(), full_loss.detach())
    assert_close(micro_prediction.grad, full_prediction.grad)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(20261030)
    checks = [
        check_initial_identity_and_invalid_native,
        check_two_training_steps,
        check_invalid_gt_and_target_sensitivity,
        check_pooled_scale_contract,
        check_invalid_predictions_stay_in_denominator,
        check_all_void_and_mixed_batches,
        check_only_valid_adjacency_is_used,
        check_microbatch_loss_and_gradient_equivalence,
    ]
    for check in checks:
        check()
        print("PASS", check.__name__)
    print(json.dumps({"status": "PASS", "device": "cpu", "checks": len(checks)}))


if __name__ == "__main__":
    main()
