from typing import Optional, Sequence

import torch
import torch.nn.functional as F


def block_aux_loss(
    z_new: torch.Tensor,
    y: torch.Tensor,
    head: torch.nn.Module,
    class_ids: Sequence[int],
) -> torch.Tensor:
    remap = torch.full(
        (int(max(class_ids)) + 1,), -1, dtype=torch.long, device=y.device
    )
    remap[torch.as_tensor(list(class_ids), device=y.device)] = torch.arange(
        len(class_ids), device=y.device
    )
    target = remap[y.clamp(max=remap.numel() - 1)]
    keep = target >= 0
    if not bool(keep.any()):
        return z_new.sum() * 0.0
    return F.cross_entropy(head(z_new[keep]), target[keep])


def old_margin_loss(
    logits: torch.Tensor,
    y: torch.Tensor,
    old_ids: Sequence[int],
    margin: float,
) -> torch.Tensor:
    if len(old_ids) == 0:
        return logits.sum() * 0.0
    old = torch.as_tensor(list(old_ids), device=logits.device)
    true = logits.gather(1, y.unsqueeze(1))  # (B, 1)
    hardest = logits.index_select(1, old).max(dim=1, keepdim=True).values
    return F.relu(hardest - true + margin).mean()


def new_block_leak(
    z_new: torch.Tensor, anchor: Optional[torch.Tensor] = None
) -> torch.Tensor:
    d = z_new if anchor is None else z_new - anchor
    return d.pow(2).sum(dim=1).mean()
