"""Model of the federated Class-IL framework.

shared branch  feature_extractor -> adapter_global        (FedAvg'd, prototypes aggregated
                                                           by the server)
local branch   LocalDERBranch: the client's own extractors (DER-like, private)
global blocks  incorporated DER blocks (frozen extractors promoted by the vote protocol)
classifier     PrototypeClassifier: cosine to class prototypes, one prototype per class
               and block, a class scores on the blocks it owns
"""

import copy
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.blocks.Adapter import Adapter
from src.model.blocks.LocalBranch import LocalDERBranch
from src.model.layers.PrototypeClassifier import PrototypeClassifier


def count_parameters(module: nn.Module, trainable_only: bool = False) -> int:
    """Number of scalar parameters (nn.Parameter) of `module`.
    Buffers are NOT counted: they are not learned by gradient,
    they come from the server's prototype aggregation.
    """
    return sum(
        p.numel() for p in module.parameters() if p.requires_grad or not trainable_only
    )


class FeatureExtractor(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(
            input_dim, out_channels=32, kernel_size=7, stride=1, padding=1
        )
        self.norm1 = nn.GroupNorm(num_groups=8, num_channels=32)
        self.conv2 = nn.Conv1d(32, out_channels=64, kernel_size=5, stride=2, padding=1)
        self.norm2 = nn.GroupNorm(num_groups=8, num_channels=64)
        self.conv3 = nn.Conv1d(64, out_channels=128, kernel_size=5, stride=2, padding=1)
        self.norm3 = nn.GroupNorm(num_groups=8, num_channels=128)

        self.gru = nn.GRU(
            input_size=128, hidden_size=hidden_dim, batch_first=True, num_layers=1
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        x = F.relu(self.norm1(self.conv1(x)), inplace=True)
        x = F.relu(self.norm2(self.conv2(x)), inplace=True)
        x = F.relu(self.norm3(self.conv3(x)), inplace=True)

        x = self.dropout(x)

        x = x.permute(0, 2, 1)
        gru_out, _ = self.gru(x)
        return gru_out.mean(dim=1)


class FCLModel(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        d_hat_global: int = 16,
        classifier_scale_init: float = 20.0,
        der_block_dim: int = 32,
        der_max_modules: int = 4,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.feature_extractor = FeatureExtractor(input_dim, hidden_dim)
        self.adapter_global = Adapter(
            in_features=hidden_dim, down_features=d_hat_global
        )
        self.classifier = PrototypeClassifier(
            embedding_dim=hidden_dim, scale_init=classifier_scale_init
        )
        # Private extractors of the client, grown one per class step (DER-like).
        self.der_branch = LocalDERBranch(
            lambda width: FeatureExtractor(input_dim, width),
            block_dim=der_block_dim,
            max_modules=der_max_modules,
        )
        # Incorporated DER blocks: frozen extractors promoted from a client's local branch
        # to the global model (never averaged: identical on every client by construction).
        self.global_der = nn.ModuleList()
        self.global_der_dims: list = []

    # -------------------------------- embeddings ----------------------------------
    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """Shared embedding (what the server aggregates prototypes of)."""
        return self.adapter_global(self.feature_extractor(x))

    def embed_der(self, x: torch.Tensor):
        """(h_shared, [z_1..z_M]): the shared embedding and one block per local extractor."""
        return self.embed(x), self.der_branch(x)

    def global_blocks(self, x: torch.Tensor) -> list:
        out = []
        with torch.no_grad():
            for m in self.global_der:
                m.eval()
                out.append(m(x))
        return out

    def embed_blocks(self, x: torch.Tensor):
        """(h_shared, global blocks, local blocks)."""
        h_shared, z_local = self.embed_der(x)
        return h_shared, self.global_blocks(x), z_local

    def predict_logits(self, x: torch.Tensor, branch: str = "local") -> torch.Tensor:
        """Class scores. branch='global' uses what every client shares (shared embedding
        and incorporated blocks); 'local' adds the client's own extractors."""
        h = self.embed(x)
        g = self.global_blocks(x) if self.global_der_dims else None
        z = (
            self.der_branch(x)
            if branch == "local" and self.der_branch.num_modules > 0
            else None
        )
        logits = self.classifier(h, z, g)
        valid = self.classifier.valid_classes()
        if bool(valid.any()):
            logits = logits.masked_fill(~valid, float("-inf"))
        return logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.predict_logits(x)

    # ------------------------------ bookkeeping ------------------------------------
    def load_global_der_topology(self, dims: list) -> None:
        """Make the list of incorporated DER blocks match `dims` (widths). Blocks that
        already match keep their weights; the rest is rebuilt (weights come from
        set_global_arrays) and every block is frozen."""
        dims = [int(d) for d in dims]
        if dims == self.global_der_dims:
            return
        device = next(self.parameters()).device
        keep = 0
        while (
            keep < min(len(dims), len(self.global_der_dims))
            and dims[keep] == self.global_der_dims[keep]
        ):
            keep += 1
        mods = list(self.global_der)[:keep]
        for w in dims[keep:]:
            mods.append(FeatureExtractor(self.input_dim, w).to(device))
        self.global_der = nn.ModuleList(mods)
        for m in self.global_der:
            for p_ in m.parameters():
                p_.requires_grad_(False)
            m.eval()
        self.global_der_dims = dims
        self.sync_global_classifier_blocks()

    def sync_global_classifier_blocks(self) -> None:
        """Keep the classifier's global-block buffers aligned with the model's blocks."""
        clf = self.classifier
        while len(clf.global_dims) > len(self.global_der_dims):
            clf.drop_last_global_block()
        for g in range(len(clf.global_dims)):
            if clf.global_dims[g] != self.global_der_dims[g]:
                while len(clf.global_dims) > g:
                    clf.drop_last_global_block()
                break
        while len(clf.global_dims) < len(self.global_der_dims):
            clf.add_global_block(self.global_der_dims[len(clf.global_dims)])

    # ------------------------------ bookkeeping ------------------------------------
    def parameter_report(self) -> dict[str, int]:
        """Parameter counts per component.

        shared     feature_extractor + adapter_global + incorporated blocks
                   (what the server distributes)
        local      classifier + the client's own extractors (stays on the client)
        total      what one client runs at inference
        trainable  subset of `total` with requires_grad=True
        """
        parts = {
            "feature_extractor": count_parameters(self.feature_extractor),
            "adapter_global": count_parameters(self.adapter_global),
            "global_der": count_parameters(self.global_der),
            "der_branch": count_parameters(self.der_branch),
            "classifier": count_parameters(self.classifier),
        }
        shared = (
            parts["feature_extractor"] + parts["adapter_global"] + parts["global_der"]
        )
        local = parts["classifier"] + parts["der_branch"]
        trainable = sum(
            count_parameters(m, trainable_only=True)
            for m in (
                self.feature_extractor,
                self.adapter_global,
                self.classifier,
                self.der_branch,
            )
        )
        return {
            **parts,
            "shared": shared,
            "local": local,
            "total": shared + local,
            "trainable": trainable,
        }

    def global_branch_parameters(self) -> list[nn.Parameter]:
        return [
            p
            for module in (self.feature_extractor, self.adapter_global)
            for p in module.parameters()
        ]

    def frozen_global_embed_fn(self) -> Callable[[torch.Tensor], torch.Tensor]:
        """Snapshot of the shared embedding (KD teacher)."""
        frozen_fe = copy.deepcopy(self.feature_extractor)
        frozen_ag = copy.deepcopy(self.adapter_global)
        for module in (frozen_fe, frozen_ag):
            module.eval()
            for p in module.parameters():
                p.requires_grad_(False)

        def _embed_global(x: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                return frozen_ag(frozen_fe(x))

        return _embed_global

    def get_global_arrays(self) -> dict:
        sd = {}
        for k, v in self.feature_extractor.state_dict().items():
            sd[f"feature_extractor.{k}"] = v
        for k, v in self.adapter_global.state_dict().items():
            sd[f"adapter_global.{k}"] = v
        for i, block in enumerate(self.global_der):
            for k, v in block.state_dict().items():
                sd[f"global_der.{i}.{k}"] = v
        return sd

    def set_global_arrays(self, state_dict: dict) -> None:
        def sub(prefix: str) -> dict:
            return {
                k[len(prefix) :]: v
                for k, v in state_dict.items()
                if k.startswith(prefix)
            }

        self.feature_extractor.load_state_dict(sub("feature_extractor."))
        self.adapter_global.load_state_dict(sub("adapter_global."))
        gd: dict = {}
        for k, v in sub("global_der.").items():
            idx_str, rest = k.split(".", 1)
            gd.setdefault(int(idx_str), {})[rest] = v
        if len(gd) != len(self.global_der):
            raise RuntimeError(
                f"State dict has {len(gd)} global DER block(s) but the model has "
                f"{len(self.global_der)}. Call load_global_der_topology() first."
            )
        for idx, sd_ in gd.items():
            self.global_der[idx].load_state_dict(sd_)
