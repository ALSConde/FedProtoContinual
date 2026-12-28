"""Server side of the incorporation of DER blocks (enable-incorporation).

What is promoted
----------------
A client proposes its NEWEST local extractor (a self-contained module: raw input -> block
features). If the voters accept it, it becomes a GLOBAL block: frozen, identical on every
client, distributed with the global arrays (`global_der.<i>.*`). It is never averaged, so it
cannot drift, and a class that already has a prototype in it keeps it exactly.

Prototypes of a global block
----------------------------
Each client reports, per global block and per class it holds data of, the sum and count of
that block's features (`gblock_stats`). The server keeps cumulative sums, hence the global
prototype of (block, class) is the count-weighted mean over every client and round that
contributed. Classes that were learned before the block existed never get a prototype and do
not score on it (ownership, see PrototypeClassifier).

Protocol (one candidate at a time, mirrors the adapter protocol)
    train round    client replies propose_der=True + candidate_der (module weights)
    evaluate round voters attach the candidate as an extra block and compare their validation
                   accuracy with / without it; quorum of yes-votes accepts
    afterwards     the block is injected into the arrays; for `monitor_rounds` evaluate rounds
                   the mean client accuracy is compared with the pre-incorporation baseline
                   and the block is REVERTED (dropped) if it fell by more than the tolerance.
"""

import io
import pickle
from collections import deque
from typing import Iterable, Optional

import torch
from flwr.app import ArrayRecord, ConfigRecord, Message


class DerIncorporationState:
    def __init__(
        self,
        enabled: bool = True,
        quorum: float = 0.5,
        max_blocks: int = 3,
        monitor_rounds: int = 3,
        degrade_tolerance: float = 0.05,
        baseline_window: int = 3,
    ) -> None:
        self.enabled = bool(enabled)
        self.quorum = float(quorum)
        self.max_blocks = int(max_blocks)
        self.monitor_rounds = int(monitor_rounds)
        self.degrade_tolerance = float(degrade_tolerance)
        self.blocks: list[dict] = []  # {"width": int, "state": dict[str, Tensor]}
        self.pending: Optional[dict] = None  # {"partition_id", "bytes"}
        self._gsum: list[dict] = []  # per block: class -> sum vector
        self._gcnt: list[dict] = []  # per block: class -> count
        self._acc_hist: deque = deque(maxlen=max(baseline_window, 1))
        self._watch: Optional[dict] = None
        self._signal: Optional[str] = (
            None  # "accepted" | "rejected" | "reverted" | "confirmed"
        )
        self.n_proposed = self.n_accepted = self.n_rejected = self.n_reverted = 0

    # ------------------------------------------------------------------ helpers
    @property
    def topology(self) -> list:
        return [b["width"] for b in self.blocks]

    @property
    def locked(self) -> bool:
        return (
            self.pending is not None
            or self._watch is not None
            or len(self.blocks) >= self.max_blocks
        )

    def block_prototypes(self) -> dict:
        """{g: (mu (K, d), ids (K,))} for every global block that has statistics."""
        out = {}
        for g in range(len(self.blocks)):
            ids = sorted(self._gsum[g].keys())
            if not ids:
                continue
            mu = torch.stack(
                [self._gsum[g][c] / max(self._gcnt[g][c], 1.0) for c in ids]
            )
            out[g] = (mu, torch.tensor(ids, dtype=torch.long))
        return out

    def metrics_snapshot(self) -> dict:
        return {
            "der_global_blocks": float(len(self.blocks)),
            "der_proposed": float(self.n_proposed),
            "der_accepted": float(self.n_accepted),
            "der_rejected": float(self.n_rejected),
            "der_reverted": float(self.n_reverted),
        }

    # ------------------------------------------------------------------ train phase
    def on_configure_train(
        self, arrays: ArrayRecord, config: ConfigRecord
    ) -> ArrayRecord:
        if not self.enabled:
            return arrays
        sd = {
            k: v
            for k, v in arrays.to_torch_state_dict().items()
            if not k.startswith("global_der.")
        }
        for i, b in enumerate(self.blocks):
            for k, v in b["state"].items():
                sd[f"global_der.{i}.{k}"] = v
        self._set_config(config)
        signal, self._signal = self._signal, None
        config["der_signal"] = signal if signal is not None else "none"
        return ArrayRecord(sd)

    def _set_config(self, config: ConfigRecord) -> None:
        config["global_der_topology"] = pickle.dumps(self.topology)
        config["global_block_prototypes"] = pickle.dumps(self.block_prototypes())
        config["candidacy_locked"] = self.locked

    def on_aggregate_train(self, replies: Iterable[Message]) -> None:
        if not self.enabled:
            return
        replies = [r for r in replies if r.has_content()]
        self._absorb_block_stats(replies)
        if self.locked:
            return
        best = None
        for r in replies:
            cfg = r.content.get("config")
            if cfg is not None and cfg.get("propose_der", False):
                q = float(cfg.get("candidate_quality", 0.0))
                if best is None or q > best["quality"]:
                    best = {
                        "partition_id": int(cfg["candidate_partition_id"]),
                        "bytes": cfg["candidate_der"],
                        "quality": q,
                    }
        if best is not None:  # one candidate at a time: the best-separating module
            self.pending = best
            self.n_proposed += 1

    def _absorb_block_stats(self, replies: list) -> None:
        for r in replies:
            cfg = r.content.get("config")
            if cfg is None or "gblock_stats" not in cfg:
                continue
            stats = pickle.loads(cfg["gblock_stats"])
            for g, (sums, counts, ids) in stats.items():
                if g >= len(self.blocks):
                    continue  # stale reply from before a reversion
                for row, n, c in zip(sums, counts.tolist(), ids.tolist()):
                    self._gsum[g][c] = self._gsum[g].get(c, 0.0) + row.double()
                    self._gcnt[g][c] = self._gcnt[g].get(c, 0.0) + n

    # ------------------------------------------------------------------ evaluate phase
    def on_configure_evaluate(self, arrays: ArrayRecord, config: ConfigRecord) -> None:
        if not self.enabled:
            return
        self._set_config(config)
        if self.pending is not None:
            config["vote_round"] = True
            config["candidate_der"] = self.pending["bytes"]
            config["candidate_partition_id"] = self.pending["partition_id"]
        else:
            config["vote_round"] = False

    def on_aggregate_evaluate(self, replies: Iterable[Message], metrics) -> None:
        if not self.enabled:
            return
        replies = [r for r in replies if r.has_content()]
        acc = None if metrics is None else metrics.get("eval_acc")
        if self.pending is not None:
            self._tally(replies)
        elif acc is not None:
            self._monitor(float(acc))
            self._acc_hist.append(float(acc))

    def _tally(self, replies: list) -> None:
        yes = total = 0.0
        for r in replies:
            m = r.content.get("metrics")
            if m is None or float(m.get("der_voter", 0.0)) <= 0.0:
                continue
            total += 1.0
            yes += float(m.get("der_vote", 0.0))
        candidate, self.pending = self.pending, None
        if total <= 0 or yes / total < self.quorum:
            self.n_rejected += 1
            self._signal = "rejected"
            return
        obj = torch.load(
            io.BytesIO(candidate["bytes"]), map_location="cpu", weights_only=False
        )
        self.blocks.append({"width": int(obj["width"]), "state": obj["state"]})
        self._gsum.append({})
        self._gcnt.append({})
        baseline = sum(self._acc_hist) / len(self._acc_hist) if self._acc_hist else None
        self._watch = {"baseline": baseline, "accs": []}
        self.n_accepted += 1
        self._signal = "accepted"

    def _monitor(self, acc: float) -> None:
        w = self._watch
        if w is None:
            return
        w["accs"].append(acc)
        if len(w["accs"]) < self.monitor_rounds:
            return
        mean = sum(w["accs"]) / len(w["accs"])
        self._watch = None
        if w["baseline"] is not None and mean < w["baseline"] - self.degrade_tolerance:
            self.blocks.pop()
            self._gsum.pop()
            self._gcnt.pop()
            self.n_reverted += 1
            self._signal = "reverted"
        else:
            self._signal = "confirmed"
