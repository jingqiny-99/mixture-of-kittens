"""Check pre-FC2 route scaling against an independent BF16 autograd graph."""

import pytest
import torch
import torch.distributed as dist

from mok import _C, functional
from .utils import BF16_TOLERANCE, check_correctness


def _oracle(x, probabilities, routes, weights):
    accumulator = torch.zeros_like(x)
    post_projection = torch.zeros_like(x, dtype=torch.float32)
    for slot in range(routes.shape[1]):
        gate = (x @ weights[0][slot].T).float()
        up = (x @ weights[1][slot].T).float()
        hidden = ((4 * torch.tanh(gate * 0.25) * torch.sigmoid(gate)) * (25 * torch.tanh(up * 0.04))).bfloat16()
        probability = probabilities[:, slot, None].masked_fill(routes[:, slot, None] < 0, 0.0)
        pre = (hidden.float() * probability).bfloat16() @ weights[2][slot].T
        accumulator = accumulator + pre
        post_projection += (hidden @ weights[2][slot].T).float() * probability
    return accumulator, post_projection.bfloat16()


@pytest.mark.parametrize("custom_op", [False, True])
def test_reference_pre_fc2_gate(context, monkeypatch, custom_op):
    rank, world, device = context
    if custom_op:
        monkeypatch.setattr(functional, "_eager_dispatch", lambda operands: False)
    # Each rank owns the same two experts, but receives distinct tokens and probabilities
    # from its predecessor. A diagonal FC2 exposes gate-rounding order without GEMM noise.
    torch.manual_seed(2026 + rank)
    n, width = 512, 256
    x = torch.randn(n, width, dtype=torch.bfloat16, device=device)
    probabilities = torch.rand(n, 2, device=device)
    dy = 0.125 * torch.randn_like(x)
    identity = torch.eye(width, device=device, dtype=torch.bfloat16)
    weights = [torch.stack([a * identity, b * identity]) for a, b in ((1.0, -0.75), (0.75, 1.25), (1.375, 0.625))]
    remote_first = 2 * ((rank + 1) % world)
    routes = torch.tensor([remote_first, remote_first + 1], dtype=torch.int32, device=device).repeat(n, 1)
    routes[::19, 0] = -1
    routes[0, 1] = -1

    config = functional.MoKConfig(2, 2, 256, 512, 1.5, reference_pre_fc2_gate=True)
    workspace = functional.get_workspace(
        config, dist.group.WORLD, device=device, num_local_tokens=n, hidden_size=width, topk=2,
    )
    schedule = functional.build_schedule(workspace, config, routes, num_local_experts=2)
    args = (config, workspace, schedule, x, probabilities, None, None, None, *weights)
    if not _C.strict_bf16_reference_situ:
        with pytest.raises(RuntimeError, match="MOK_BUILD_STRICT_BF16=1"):
            functional.forward(*args, situ_beta=(4.0, 25.0))
        return
    result, ctx = functional.forward(*args, situ_beta=(4.0, 25.0))
    backward = functional.backward(
        config, workspace, schedule, ctx, dy, x, probabilities, None, None, None, *weights,
    )

    ref_x = x.detach().requires_grad_()
    ref_probabilities = probabilities.detach().requires_grad_()
    ref_weights = [w.detach().requires_grad_() for w in weights]
    expected, post = _oracle(ref_x, ref_probabilities, routes, ref_weights)
    d_x, d_p, *d_weights = torch.autograd.grad(expected, (ref_x, ref_probabilities, *ref_weights), dy)
    # The oracle discriminates the placement of the BF16 rounding boundary.
    pre_error = (result.float() - expected.float()).abs().sum()
    post_error = (result.float() - post.float()).abs().sum()
    errors = torch.stack((pre_error, post_error)).detach()
    dist.all_reduce(errors)
    assert errors[0] < 0.05 * errors[1]
    for name, ref, actual in (("Y", expected, result), ("dX", d_x, backward[0]), ("dP", d_p, backward[1])):
        check_correctness(name, ref, actual, BF16_TOLERANCE)
    for ref, actual in zip(d_weights, backward[2:5], strict=True):
        # The local expert processed the predecessor's batch.
        all_weight_grads = [torch.empty_like(ref) for _ in range(world)]
        dist.all_gather(all_weight_grads, ref.contiguous())
        check_correctness("dW", all_weight_grads[(rank - 1) % world], actual, BF16_TOLERANCE)
