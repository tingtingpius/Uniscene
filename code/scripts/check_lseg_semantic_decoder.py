"""Run with Python + PyTorch; uses CPU only and does not load either backbone."""

import torch

from lseg_semantic_decoder import LSegSemanticDecoder, semantic_ce_loss


def main() -> None:
    torch.manual_seed(7)
    torch.set_num_threads(2)
    decoder = LSegSemanticDecoder(in_channels=16, hidden_channels=32)
    features = torch.randn(2, 16, 9, 13, dtype=torch.float16)

    with torch.no_grad():
        logits = decoder(features)
        assert logits.shape == (2, 20, 256, 256)
        assert logits.dtype == torch.float32 and torch.isfinite(logits).all()
        zero_logits = decoder(torch.zeros_like(features), output_size=(17, 21))
        assert torch.isfinite(zero_logits).all(), "Zero feature vectors must be safe."
        normalized_logits = decoder(features.float(), output_size=(17, 21))
        scaled_logits = decoder(features.float() * 100.0, output_size=(17, 21))
        torch.testing.assert_close(normalized_logits, scaled_logits, rtol=1e-4, atol=1e-5)

    # Only two pixels are annotated; verify both endpoint classes and ignored gradients.
    probe = torch.zeros(1, 20, 2, 2)
    probe[0, 0, 0, 0] = 2.0
    probe[0, 19, 1, 0] = 3.0
    probe[0, :, 0, 1] = torch.linspace(-100.0, 100.0, 20)
    probe.requires_grad_()
    probe_labels = torch.tensor([[[1, 0], [20, 0]]], dtype=torch.uint8)
    loss = semantic_ce_loss(probe, probe_labels)
    expected = (
        torch.logsumexp(probe[0, :, 0, 0], dim=0) - probe[0, 0, 0, 0]
        + torch.logsumexp(probe[0, :, 1, 0], dim=0) - probe[0, 19, 1, 0]
    ) / 2.0
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert probe.grad[:, :, :, 1].count_nonzero().item() == 0
    assert probe.grad[:, :, :, 0].abs().sum().item() > 0

    optimizer = torch.optim.SGD(decoder.parameters(), lr=0.1)
    before = {name: parameter.detach().clone() for name, parameter in decoder.named_parameters()}
    labels = torch.randint(1, 21, (2, 17, 21))
    labels[:, :3, :] = 0
    optimizer.zero_grad(set_to_none=True)
    train_loss = semantic_ce_loss(decoder(features, output_size=(17, 21)), labels)
    assert torch.isfinite(train_loss) and train_loss.item() > 0
    train_loss.backward()
    for name, parameter in decoder.named_parameters():
        assert parameter.grad is not None, f"Missing gradient: {name}"
        assert torch.isfinite(parameter.grad).all(), f"Non-finite gradient: {name}"
    optimizer.step()
    for name in ("projection.0.weight", "refinement.0.weight", "classifier.weight"):
        assert not torch.equal(before[name], dict(decoder.named_parameters())[name]), name

    all_void_logits = decoder(features, output_size=(17, 21))
    all_void_logits.retain_grad()
    optimizer.zero_grad(set_to_none=True)
    void_loss = semantic_ce_loss(all_void_logits, torch.zeros_like(labels))
    assert void_loss.requires_grad and void_loss.item() == 0.0
    void_loss.backward()
    assert all_void_logits.grad.count_nonzero().item() == 0
    for parameter in decoder.parameters():
        assert parameter.grad is not None and parameter.grad.count_nonzero().item() == 0

    restored = LSegSemanticDecoder(**decoder.decoder_config)
    restored.load_state_dict(decoder.state_dict())
    with torch.no_grad():
        torch.testing.assert_close(restored(features), decoder(features))
        # A known classifier winner must map channel 19 to scoring label 20.
        restored.classifier.weight.zero_()
        restored.classifier.bias.zero_()
        restored.classifier.bias[-1] = 1.0
        predictions = restored(features).argmax(dim=1) + 1
        assert predictions.shape == (2, 256, 256)
        assert predictions.min().item() >= 1 and predictions.max().item() <= 20
        assert torch.all(predictions == 20)

    try:
        semantic_ce_loss(torch.zeros(1, 20, 1, 1), torch.tensor([[[21]]]))
    except ValueError:
        pass
    else:
        raise AssertionError("Out-of-range semantic labels must be rejected.")

    print("PASS: CPU shape, normalization, void/mapping loss, backward, updates, config, and scoring labels.")
    print(f"Decoder parameters: {sum(parameter.numel() for parameter in decoder.parameters()):,}")
    print(f"Synthetic training loss: {train_loss.item():.6f}")


if __name__ == "__main__":
    main()
