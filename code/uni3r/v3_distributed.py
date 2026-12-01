"""Synchronization for the unsharded V3 auxiliary parameters."""
import torch
import torch.distributed as dist


@torch.no_grad()
def sync_trainable(module):
    if dist.is_initialized():
        for p in module.parameters():
            if p.requires_grad:
                dist.broadcast(p, src=0)


def average_gradients(parameters):
    if not dist.is_initialized():
        return
    parameters = list(parameters)
    present = torch.tensor([p.grad is not None for p in parameters],
                           device=parameters[0].device, dtype=torch.int32)
    dist.all_reduce(present)
    for p, count in zip(parameters, present.tolist()):
        if count == 0:
            continue
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        dist.all_reduce(p.grad)
        p.grad.div_(dist.get_world_size())


@torch.no_grad()
def assert_synced(module):
    if not dist.is_initialized():
        return
    maximum = None
    for p in module.parameters():
        if not p.requires_grad:
            continue
        reference = p.detach().clone()
        dist.broadcast(reference, src=0)
        difference = (p - reference).abs().max()
        maximum = difference if maximum is None else torch.maximum(maximum, difference)
    dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
    if maximum.item() != 0:
        raise RuntimeError(f"V3 auxiliary parameters diverged: {maximum.item()}")
