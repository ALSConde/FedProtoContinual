"""Local branch with its OWN feature extractors, grown DER-style (Yan et al., 2021).

The branch is a list of extractors F_1..F_M that read the raw input x (not the shared
features). At every expansion:

* all existing extractors are frozen (parameters and, since they contain dropout, train mode);
* a new extractor F_{M+1} is added and is the only trainable one. It is initialised from the
  previous one when the widths match (fast adaptation / forward transfer, as in DER);
* the embedding of x becomes  [z_1(x), ..., z_{M+1}(x)]  (one block per extractor).

Because a frozen extractor never changes, the block of an old class that was computed when
the class was learned stays EXACT for ever: this is the preservation mechanism. Nothing of
this branch is ever sent to the server (it is saved in the client's own state), so it also
adds no communication cost.
"""

from typing import Any, Callable, Optional

import torch
import torch.nn as nn


class LocalDERBranch(nn.Module):
    def __init__(
        self,
        extractor_factory: Callable[[int], nn.Module],
        block_dim: int,
        max_modules: int = 4,
    ) -> None:
        super().__init__()
        self.factory = extractor_factory
        self.block_dim = int(block_dim)
        self.max_modules = int(max_modules)
        self.extractors = nn.ModuleList()
        self.block_dims: list[int] = []

    # ----------------- Structure -----------------
    @property
    def num_modules(self) -> int:
        return len(self.extractors)

    def can_expand(self) -> bool:
        return self.num_modules < self.max_modules

    # ----------------- Module Management -----------------
    def add_modules(
        self, width: Optional[int] = None, init_from_prev: bool = True
    ) -> int:
        """Freeze every existing extractor and append a new trainable one.
        Returns the 1-based index of the new block."""
        if not self.can_expand():
            raise RuntimeError(
                f"local branch already has max_modules={self.max_modules} extractors"
            )
        width = self.block_dim if width is None else int(width)
        device = next(self.parameters()).device if self.num_modules else None
        for module in self.extractors:
            for p in module.parameters():
                p.requires_grad_(False)
            module.eval()
        new = self.factory(width)
        if device is not None:
            new = new.to(device)
        if init_from_prev and self.num_modules and self.block_dims[-1] == width:
            new.load_state_dict(self.extractors[-1].state_dict())
        self.extractors.append(new)
        self.block_dims.append(width)
        return self.num_modules

    # ----------------- Behaviour -----------------
    def train(self, mode: bool = True):
        super().train(mode)
        for module in list(self.extractors)[:-1]:
            module.eval()
        return self

    def newest_parameters(self):
        return list(self.extractors[-1].parameters()) if self.num_modules else []

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        blocks = []
        last = self.num_modules - 1
        for i, module in enumerate(self.extractors):
            if i < last:
                with torch.no_grad():
                    blocks.append(module(x))
            else:
                blocks.append(module(x))
        return blocks

    def export_state(self) -> dict:
        """Picklable snapshot (the factory is a closure, so the module itself is not)."""
        return {
            "block_dims": list(self.block_dims),
            "state": {k: v.detach().cpu() for k, v in self.state_dict().items()},
        }

    def load_state(self, snapshot: dict, device=None) -> None:
        """Rebuild the extractors listed in `snapshot` (all but the last frozen) and load
        their weights. Existing extractors are discarded."""
        self.extractors = nn.ModuleList()
        self.block_dims = []
        for width in snapshot["block_dims"]:
            self.add_modules(width, init_from_prev=False)
        self.load_state_dict(snapshot["state"])
        if device is not None:
            self.to(device)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
