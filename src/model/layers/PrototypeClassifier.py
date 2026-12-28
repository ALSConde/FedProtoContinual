import torch
import torch.nn as nn
import torch.nn.functional as F


class PrototypeClassifier(nn.Module):
    """
    Classifier based on prototypes with cosine similarity.

    Weights Wc are normalized prototypes — not trainable by gradient.
    They are updated analytically from the server's federated aggregation through update_from_global().

    Suports incremental class growth across federated rounds:
    new classes are dynamically added without reinitializing existing ones.

    Forward:
        logits_c = h · Wc  where h and Wc are L2-normalized
        equivalent to: logits = F.linear(F.normalize(h), F.normalize(prototypes))

    Attributes:
        num_classes     : number of knownledged classes
        embedding_dim   : dimension of the input features (h)
        prototypes      : buffer (num_classes, embedding_dim) with μc without normalization
                          for compatibility with EMA updates.
    """

    def __init__(self, embedding_dim: int, scale_init: float = 20.0):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.num_classes = 0

        self.scale = nn.Parameter(
            torch.tensor(scale_init)
        )  # Learnable scale for sharper softmax distribution, as in cosine classifiers

        self.register_buffer(
            "prototypes",
            torch.empty(0, embedding_dim),
        )

        # ---- optional LOCAL blocks (DER-like local branch) -------------------------
        # Block 0 is the shared embedding (prototypes above, aggregated by the server).
        # Blocks 1..M are the features of the client's own extractors; their prototypes are
        # private (never sent) and a class only owns the blocks that existed when it was
        # learned, see `owned`. Without local blocks the classifier is exactly the old one.
        self.local_dims: list = []
        self.local_weight = 1.0
        # weight of the SHARED block in the mean of cosines (its old prototypes drift with
        # every FedAvg round, the local frozen blocks do not): 1.0 = same as a local block.
        self.shared_weight = 1.0
        # "cos": weighted mean of the block cosines. "typ": typicality score, see
        # forward_blocks. Per (class, block) statistics of the cosine of the class's OWN
        # training samples, (mean, std), measured when the class is learned.
        self.score_mode = "cos"
        self.typ_temp = 1.0
        self.typ_default = (0.8, 0.15)
        self.register_buffer("sstat", torch.zeros(0, 2))

        # ---- GLOBAL blocks: incorporated (frozen, shared) extractors ----------------------
        # Same structure as the local blocks, but their prototypes are aggregated by the
        # server and a class "owns" a global block when the server has a prototype for it
        # (norm > 0): classes learned before the block existed never get one, so they simply
        # do not score on it (preservation by ownership, no estimate is invented).
        self.global_dims: list = []
        self.global_weight = 1.0
        self.register_buffer("owned", torch.zeros(0, 0, dtype=torch.bool))

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, h: torch.Tensor, z_blocks=None, g_blocks=None) -> torch.Tensor:
        """
        Compute logits with cossine similarity between h and the prototypes.

        Args:
            h: final features of the model, shape (batch_size, embedding_dim)

        Returns:
            logits: shape (batch_size, num_classes)
                    values in [-1, 1], scaled by self.scale for sharper softmax distribution
        """
        if self.num_classes == 0:
            raise RuntimeError(
                "PrototypeClassifier does not have initialized classes. "
                "Call update_from_global() before forward."
            )

        if (z_blocks is not None and len(self.local_dims) > 0) or (
            g_blocks is not None and len(self.global_dims) > 0
        ):
            return self.forward_blocks(h, z_blocks or [], g_blocks or [])
        h_norm = F.normalize(h, dim=1)  # (B, D)
        w_norm = F.normalize(self.prototypes, dim=1)  # (C, D)
        return F.linear(h_norm, w_norm) * self.scale  # (B, C)

    # ------------------------------------------------------------------
    # Local blocks (DER-like local branch): preservation by ownership
    # ------------------------------------------------------------------

    def add_local_block(self, dim: int) -> int:
        """Register a new local block (prototype buffer + ownership column). Returns its
        0-based index among the local blocks. Existing classes do NOT own it."""
        j = len(self.local_dims)
        self.register_buffer(
            f"lproto_{j}",
            torch.zeros(self.num_classes, dim, device=self.prototypes.device),
        )
        self.register_buffer(
            f"lstat_{j}",
            torch.zeros(self.num_classes, 2, device=self.prototypes.device),
        )
        col = torch.zeros(
            self.num_classes, 1, dtype=torch.bool, device=self.prototypes.device
        )
        base = (
            self.owned
            if len(self.local_dims) > 0
            else torch.zeros(
                self.num_classes, 0, dtype=torch.bool, device=self.prototypes.device
            )
        )
        self.owned = torch.cat([base, col], dim=1)
        self.local_dims.append(int(dim))
        return j

    def valid_classes(self) -> torch.Tensor:
        """(C,) bool: classes that have a prototype in at least one block. With a
        permuted class order the classifier has rows of classes not yet seen by anyone; at
        inference those must not be predicted (a zero prototype scores cosine 0)."""
        valid = self.prototypes.norm(dim=1) > 0
        valid = valid | self.locally_owned()
        for g in range(len(self.global_dims)):
            valid = valid | (self.global_prototypes(g).norm(dim=1) > 0)
        return valid

    def locally_owned(self) -> torch.Tensor:
        """(C,) bool: classes owned by at least one local block."""
        if len(self.local_dims) == 0:
            return torch.zeros(
                self.num_classes, dtype=torch.bool, device=self.prototypes.device
            )
        return self.owned.any(dim=1)

    def local_prototypes(self, j: int) -> torch.Tensor:
        return getattr(self, f"lproto_{j}")

    def set_stats(self, j: int, class_ids: torch.Tensor, stats: torch.Tensor) -> None:
        """(mean, std) of the own-class cosine for block j (j=-1: the shared block)."""
        if j < 0:
            if self.sstat.shape[0] < self.num_classes:
                pad = torch.zeros(
                    self.num_classes - self.sstat.shape[0], 2, device=self.sstat.device
                )
                self.sstat = torch.cat([self.sstat, pad], dim=0)
            self.sstat[class_ids.to(self.sstat.device)] = stats.to(self.sstat.device)
        else:
            buf = getattr(self, f"lstat_{j}")
            buf[class_ids.to(buf.device)] = stats.to(buf.device)

    def set_local_prototypes(
        self, j: int, class_ids: torch.Tensor, protos: torch.Tensor
    ) -> None:
        buf = self.local_prototypes(j)
        ids = class_ids.to(buf.device)
        buf[ids] = protos.to(buf.device, buf.dtype)
        self.owned[ids, j] = True

    def add_global_block(self, dim: int) -> int:
        g = len(self.global_dims)
        self.register_buffer(
            f"gproto_{g}",
            torch.zeros(self.num_classes, dim, device=self.prototypes.device),
        )
        self.global_dims.append(int(dim))
        return g

    def drop_last_global_block(self) -> None:
        g = len(self.global_dims) - 1
        if g >= 0:
            delattr(self, f"gproto_{g}")
            self.global_dims.pop()

    def global_prototypes(self, g: int) -> torch.Tensor:
        return getattr(self, f"gproto_{g}")

    def set_global_block_prototypes(
        self, g: int, protos: torch.Tensor, class_ids: torch.Tensor
    ) -> None:
        """Replace the server prototypes of global block g (frozen block: stationary)."""
        buf = self.global_prototypes(g)
        ids = class_ids.to(buf.device)
        ok = ids < buf.shape[0]
        buf[ids[ok]] = protos.to(buf.device, buf.dtype)[ok]

    def _block_score(self, cos: torch.Tensor, own: torch.Tensor) -> torch.Tensor:
        """Per-block similarity. "cos": the cosine itself. "z": the cosine standardised ACROSS
        the classes that own the block, per sample, so that blocks whose cosines live on
        different scales (a shared block with high cosines for every class, a local block with
        low ones) contribute comparably and classes owning different blocks can be compared.
        """
        if self.score_mode != "z":
            return cos
        mask = (own > 0).to(cos.dtype)
        n = mask.sum().clamp_min(1.0)
        mean = (cos * mask).sum(1, keepdim=True) / n
        var = (((cos - mean) ** 2) * mask).sum(1, keepdim=True) / n
        return (cos - mean) / (var + 1e-6).sqrt()

    def forward_blocks(self, h: torch.Tensor, z_blocks, g_blocks=()) -> torch.Tensor:
        """Score of a class = weighted MEAN of the cosines over the blocks it owns.

        The shared block is owned by every class that has a server prototype; local block j
        only by the classes that were learned while it existed (then its prototype is exact,
        since the extractor is frozen). The mean (not the sum) keeps classes that own a
        different number of blocks on the same scale, which is what makes the comparison
        old-vs-new fair. A class that owns no block scores -1.
        """
        if self.score_mode == "typ":
            if len(self.global_dims) > 0:
                raise ValueError("der-score='typ' does not support global blocks")
            return self._forward_typicality(h, z_blocks)
        shared_valid = (self.prototypes.norm(dim=1) > 0).to(h.dtype)
        glob_valid = [
            (self.global_prototypes(g).norm(dim=1) > 0).to(h.dtype)
            for g in range(len(self.global_dims))
        ]
        # a class that owns no other block (learned only by OTHER clients) has nothing but the
        # shared block: it keeps full weight there, otherwise it could never be predicted
        has_local = self.locally_owned().to(h.dtype)
        for gv in glob_valid:
            has_local = torch.maximum(has_local, gv)
        shared_valid = shared_valid * (
            has_local * self.shared_weight + (1.0 - has_local)
        )
        num = F.linear(F.normalize(h, dim=1), F.normalize(self.prototypes, dim=1))
        num = self._block_score(num, shared_valid) * shared_valid
        den = shared_valid.expand_as(num)
        for g, zg in enumerate(g_blocks[: len(self.global_dims)]):
            own = glob_valid[g] * self.global_weight
            cos = F.linear(
                F.normalize(zg, dim=1), F.normalize(self.global_prototypes(g), dim=1)
            )
            num = num + self._block_score(cos, own) * own
            den = den + own
        for j, z in enumerate(z_blocks[: len(self.local_dims)]):
            own = self.owned[:, j].to(h.dtype) * self.local_weight  # (C,)
            cos = F.linear(
                F.normalize(z, dim=1), F.normalize(self.local_prototypes(j), dim=1)
            )
            num = num + self._block_score(cos, own) * own
            den = den + own
        score = torch.where(den > 0, num / den.clamp_min(1e-12), -torch.ones_like(num))
        if self.score_mode == "z":
            return score * self.typ_temp
        return score * self.scale

    # ------------------------------------------------------------------
    # Update via federated aggregation
    # ------------------------------------------------------------------

    def update_from_global(
        self,
        mu_global: torch.Tensor,
        class_ids: torch.Tensor,
    ) -> None:
        """
        Updates the prototypes with the values aggregated by the server.

        Supports incremental class growth: if class_ids contains indices beyond
        the current num_classes, the prototypes buffer is expanded.

        Args:
            mu_global:  prototypes aggregated, shape (len(class_ids), embedding_dim)
                        values not normalized — normalization occurs in the forward pass
            class_ids:  1D tensor with the indices of the classes being updated
                        e.g., tensor([0, 3, 7]) to update only these classes
        """
        max_class_id = int(class_ids.max().item()) + 1

        if max_class_id > self.num_classes:
            self._expand(max_class_id)

        self.prototypes[class_ids] = mu_global.to(self.prototypes.device)

    # ------------------------------------------------------------------
    # Utils
    # ------------------------------------------------------------------

    def _expand(self, new_num_classes: int) -> None:
        """
        Expand the prototypes buffer to accommodate new classes.
        Existing prototypes are preserved; new ones are initialized with zeros
        and will be overwritten by the cold start on the first server update.
        """
        if new_num_classes <= self.num_classes:
            raise ValueError(
                f"PrototypeClassifier._expand() called with new_num_classes="
                f"{new_num_classes}, which is smaller than the current "
                f"num_classes={self.num_classes}. _expand() expects the "
                f"absolute target class count (max_class_id + 1), not a "
                f"delta/count of new classes."
            )
        extra = new_num_classes - self.num_classes
        padding = torch.zeros(
            extra,
            self.embedding_dim,
            device=self.prototypes.device,
            dtype=self.prototypes.dtype,
        )
        self.prototypes = torch.cat([self.prototypes, padding], dim=0)
        for j, dim in enumerate(self.local_dims):
            setattr(
                self,
                f"lproto_{j}",
                torch.cat(
                    [
                        self.local_prototypes(j),
                        torch.zeros(
                            extra, dim, device=padding.device, dtype=padding.dtype
                        ),
                    ],
                    dim=0,
                ),
            )
        for g, dim in enumerate(self.global_dims):
            setattr(
                self,
                f"gproto_{g}",
                torch.cat(
                    [
                        self.global_prototypes(g),
                        torch.zeros(
                            extra, dim, device=padding.device, dtype=padding.dtype
                        ),
                    ],
                    dim=0,
                ),
            )
        for j in range(len(self.local_dims)):
            st = getattr(self, f"lstat_{j}")
            setattr(
                self,
                f"lstat_{j}",
                torch.cat([st, torch.zeros(extra, 2, device=st.device)], dim=0),
            )
        if self.sstat.shape[0] > 0:
            self.sstat = torch.cat(
                [self.sstat, torch.zeros(extra, 2, device=self.sstat.device)], dim=0
            )
        if len(self.local_dims) > 0:
            self.owned = torch.cat(
                [
                    self.owned,
                    torch.zeros(
                        extra,
                        len(self.local_dims),
                        dtype=torch.bool,
                        device=padding.device,
                    ),
                ],
                dim=0,
            )
        self.num_classes = new_num_classes

    def _forward_typicality(self, h: torch.Tensor, z_blocks) -> torch.Tensor:
        """logit_c = -0.5 * mean over owned blocks of ((cos - m_cb) / s_cb)^2.

        The cosine of a sample with a prototype is only meaningful relative to what that
        class's own samples obtain (a prototype near the centre of the data has a high cosine
        with everything: hubness). Measuring each class against its own (mean, std) puts
        every class on the same chi-square-like scale, whatever the number of blocks it
        owns, which is what lets old and new classes compete fairly (cf. the p-value score
        of the toy study). Blocks without statistics use `typ_default`.
        """
        C = self.num_classes
        m0, s0 = self.typ_default
        terms, owns = [], []
        shared_valid = (self.prototypes.norm(dim=1) > 0).to(h.dtype)
        cos = F.linear(F.normalize(h, dim=1), F.normalize(self.prototypes, dim=1))
        st = self.sstat
        if st.shape[0] < C:
            st = torch.cat([st, torch.zeros(C - st.shape[0], 2, device=st.device)], 0)
        has = (st[:, 1] > 0).to(h.dtype)
        m = torch.where(has > 0, st[:, 0], torch.full_like(st[:, 0], m0))
        sd = torch.where(has > 0, st[:, 1], torch.full_like(st[:, 1], s0)).clamp_min(
            0.02
        )
        terms.append((((cos - m) / sd) ** 2) * shared_valid)
        owns.append(shared_valid.expand_as(cos))
        for j, z in enumerate(z_blocks[: len(self.local_dims)]):
            own = self.owned[:, j].to(h.dtype) * self.local_weight
            cos = F.linear(
                F.normalize(z, dim=1), F.normalize(self.local_prototypes(j), dim=1)
            )
            st = getattr(self, f"lstat_{j}")
            has = (st[:, 1] > 0).to(h.dtype)
            m = torch.where(has > 0, st[:, 0], torch.full_like(st[:, 0], m0))
            sd = torch.where(
                has > 0, st[:, 1], torch.full_like(st[:, 1], s0)
            ).clamp_min(0.02)
            terms.append((((cos - m) / sd) ** 2) * own)
            owns.append(own.expand_as(cos))
        num = sum(terms)
        den = sum(owns)
        score = torch.where(
            den > 0, -0.5 * num / den.clamp_min(1e-12), torch.full_like(num, -1e4)
        )
        return score * self.typ_temp

    def get_weights_normalized(self) -> torch.Tensor:
        """
        Returns Wc = μc / ‖μc‖ — the effective weights of the classifier.
        Useful for inspection and sending to the server if necessary.
        """
        return F.normalize(self.prototypes, dim=1)

    def __repr__(self) -> str:
        return (
            f"PrototypeClassifier("
            f"num_classes={self.num_classes}, "
            f"embedding_dim={self.embedding_dim})"
        )
