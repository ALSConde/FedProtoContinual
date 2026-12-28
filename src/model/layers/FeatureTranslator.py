"""Feature-space translator: a small closed-form map that follows the drift of an embedding.

Why it exists
-------------
Old-class prototypes live in the embedding space of the model that produced them. When that
embedding moves (the shared branch is trained by every client and averaged by the server),
a stored prototype goes stale. Semantic drift compensation (SDC, already in the project)
moves each prototype by the kernel-weighted mean shift of the LOCAL samples that sit near it;
it has no answer for a prototype that has no local sample nearby, which is the usual case in
Class-IL (the old classes are, by construction, absent from the current data).

The translator is the parametric counterpart. From pairs (h_start(x), h_end(x)) of the same
current-step samples, embedded before and after training, it fits the drift field

        delta(h) = h_end - h_start  ~  R h + b          (ridge regression)

and translates a stored prototype p to  p + (R p + b).  Two properties make it safe enough to
use without old data and fit for federated use:

* Ridge towards ZERO drift: with little or poorly conditioned evidence the map collapses to
  the identity (p unchanged), it never invents a large move.
* Additive sufficient statistics (sum xx^T, sum x delta^T, sum x, sum delta, n): clients send
  them, the server adds them and solves ONCE, so the pooled map equals the one fitted on the
  union of the client data (federated ridge regression). Nothing but second moments of the
  embeddings leaves the client, the same order of information as the class prototypes.

`max_rel_shift` clips the translated displacement to a fraction of the prototype norm: a
linear map extrapolated far from the data is the one failure mode of this idea, and the clip
bounds the damage.
"""

from dataclasses import dataclass, field
from typing import Optional

import torch


@dataclass
class RidgeStats:
    """Additive sufficient statistics of a ridge regression  y ~ x W + b  (float64)."""

    dim_in: int
    dim_out: int
    n: float = 0.0
    sx: torch.Tensor = field(default=None)
    sy: torch.Tensor = field(default=None)
    sxx: torch.Tensor = field(default=None)
    sxy: torch.Tensor = field(default=None)

    def __post_init__(self) -> None:
        if self.sx is None:
            self.sx = torch.zeros(self.dim_in, dtype=torch.float64)
            self.sy = torch.zeros(self.dim_out, dtype=torch.float64)
            self.sxx = torch.zeros(self.dim_in, self.dim_in, dtype=torch.float64)
            self.sxy = torch.zeros(self.dim_in, self.dim_out, dtype=torch.float64)

    @torch.no_grad()
    def update(self, x: torch.Tensor, y: torch.Tensor) -> None:
        x = x.detach().to(torch.float64).cpu()
        y = y.detach().to(torch.float64).cpu()
        self.n += float(x.shape[0])
        self.sx += x.sum(0)
        self.sy += y.sum(0)
        self.sxx += x.t() @ x
        self.sxy += x.t() @ y

    def merge(self, other: "RidgeStats") -> "RidgeStats":
        out = RidgeStats(self.dim_in, self.dim_out)
        out.n = self.n + other.n
        out.sx = self.sx + other.sx
        out.sy = self.sy + other.sy
        out.sxx = self.sxx + other.sxx
        out.sxy = self.sxy + other.sxy
        return out

    def as_tuple(self) -> tuple:
        return (self.dim_in, self.dim_out, self.n, self.sx, self.sy, self.sxx, self.sxy)

    @staticmethod
    def from_tuple(t: tuple) -> "RidgeStats":
        s = RidgeStats(t[0], t[1])
        s.n, s.sx, s.sy, s.sxx, s.sxy = t[2], t[3], t[4], t[5], t[6]
        return s


class FeatureTranslator:
    """Residual (drift-field) ridge translator  p -> p + R p + b."""

    def __init__(
        self,
        dim: int,
        ridge: float = 1.0,
        max_rel_shift: float = 0.5,
        min_samples: int = 8,
    ) -> None:
        self.dim = dim
        self.ridge = float(ridge)
        self.max_rel_shift = float(max_rel_shift)
        self.min_samples = int(min_samples)
        self.stats = RidgeStats(dim, dim)
        self.R: Optional[torch.Tensor] = None  # (dim, dim)
        self.b: Optional[torch.Tensor] = None  # (dim,)

    @torch.no_grad()
    def update(self, h_start: torch.Tensor, h_end: torch.Tensor) -> None:
        self.stats.update(h_start, h_end - h_start)

    def solve(self, stats: Optional[RidgeStats] = None) -> bool:
        """Solve the ridge system. Returns False (identity map) if there is too little data.

        The intercept is not penalised; the ridge is scaled by the mean variance of the input
        so `ridge` is dimensionless (1.0 = as strong as the data's own variance).
        """
        s = self.stats if stats is None else stats
        if s.n < self.min_samples:
            self.R = self.b = None
            return False
        n = s.n
        mx, my = s.sx / n, s.sy / n
        cxx = s.sxx / n - torch.outer(mx, mx)
        cxy = s.sxy / n - torch.outer(mx, my)
        scale = float(torch.trace(cxx)) / max(self.dim, 1)
        lam = self.ridge * max(scale, 1e-12)
        R = torch.linalg.solve(
            cxx + lam * torch.eye(self.dim, dtype=torch.float64), cxy
        )
        self.R = R.t().contiguous().float()  # (out, in)
        self.b = (my - mx @ R).float()
        return True

    @torch.no_grad()
    def shift(self, p: torch.Tensor) -> torch.Tensor:
        """Displacement the translator predicts for prototypes p (K, dim)."""
        if self.R is None:
            return torch.zeros_like(p)
        R, b = self.R.to(p.device), self.b.to(p.device)
        d = p @ R.t() + b
        if self.max_rel_shift > 0:
            cap = self.max_rel_shift * p.norm(dim=1, keepdim=True).clamp_min(1e-12)
            norm = d.norm(dim=1, keepdim=True).clamp_min(1e-12)
            d = d * torch.clamp(cap / norm, max=1.0)
        return d

    @torch.no_grad()
    def translate(self, p: torch.Tensor) -> torch.Tensor:
        return p + self.shift(p)
