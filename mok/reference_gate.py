"""Reference arithmetic for BF16 routed SiTU experts."""
import torch
from torch.distributed import _functional_collectives
import triton
import triton.language as tl


def scheduled_weights(workspace, schedule, weights):
    """Collect router weights and place them in the local experts' schedule order."""
    gathered = _functional_collectives.all_gather_tensor(
        weights.contiguous(), gather_dim=0, group=workspace.group_name
    )
    packed = _functional_collectives.wait_tensor(gathered).reshape(-1)
    peer = schedule.peer_rank.long()
    index = schedule.peer_token_idx.long()
    valid = (
        (torch.arange(peer.numel(), device=peer.device) < schedule.num_tokens.reshape(()))
        & (peer >= 0) & (peer < workspace.ep_size)
        & (index >= 0) & (index < weights.numel())
    )
    linear = torch.where(valid, peer * weights.numel() + index, 0)
    return torch.where(valid, packed[linear], 0.0).contiguous()


@triton.jit
def _ordered_sum(values, routes, out, width: tl.constexpr, k: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    channel = tl.program_id(1) * block + tl.arange(0, block)
    accumulator = tl.full((block,), 0., tl.float32)
    for slot in tl.static_range(k):
        expert = tl.load(routes + row * k + slot)
        branch = tl.load(values + (row * k + slot) * width + channel,
                         mask=(channel < width) & (expert >= 0), other=0.)
        accumulator = (accumulator + branch.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
    tl.store(out + row*width + channel, accumulator, mask=channel < width)


def ordered_sum(values, routes):
    """Merge preweighted BF16 contributions in the original logical selector's slot order."""
    n, k = routes.shape
    width = values.shape[-1]
    out = torch.empty((n, width), dtype=values.dtype, device=values.device)
    _ordered_sum[(n, triton.cdiv(width, 256))](values, routes, out, width, k, 256)
    return out
