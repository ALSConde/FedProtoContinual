"""Ablation flags of the framework.

Every component that an ablation study turns on/off is a run-config key (see
[tool.flwr.app.config] in pyproject.toml), so a whole experiment ladder is launched by
changing flags only:

    enable-expansion       the client grows one local extractor per class step
                           (DER-like local branch, src/client/StepExpansionPolicy.py). Off:
                           shared branch only.
    enable-incorporation   the client's newest local extractor is proposed, voted on and, if
                           accepted, becomes a frozen GLOBAL block (src/server/DerIncorporation.py)
    enable-kd              distillation of the shared embedding towards the round-start model
    fl-algorithm           "fedavg" | "fedprox" (server aggregation + client prox term)
    proximal-mu            FedProx proximal weight (only used when fl-algorithm=fedprox)
    ce-local-classes       cross-entropy restricted to the classes present in the client's
                           local data (inference still scores every seen prototype)
    proto-prepass          before local training, build provisional prototypes (local only)
                           for classes that have no server prototype yet
    proto-postpass         after local training, recompute the prototype statistics sent to
                           the server with the trained model in eval mode
    kd-scale-mode          logit scale of the KL distillation (kd-mode=kl): const (teacher and
                           student use kd-logit-scale) | local (both use the detached learned
                           classifier scale) | hybrid (teacher kd-logit-scale, student local)

Learning-rate multipliers (default 1.0, applied on top of the round lr):
lr-scale-extractor, lr-scale-adapter-global and lr-scale-local (newest local extractor +
classifier scale).

Dependencies are validated explicitly, never with a silent fallback: incorporation promotes
local extractors, so it cannot be enabled while enable-expansion is false.
"""

from dataclasses import asdict, dataclass
from typing import Any, Mapping

VALID_FL_ALGORITHMS = ("fedavg", "fedprox")
VALID_KD_SCALE_MODES = ("const", "local", "hybrid")

_TRUE = {"true", "1", "yes", "on"}
_FALSE = {"false", "0", "no", "off"}


def as_bool(value: Any, key: str) -> bool:
    if isinstance(value, bool):
        return value
    token = str(value).strip().lower()
    if token in _TRUE:
        return True
    if token in _FALSE:
        return False
    raise ValueError(
        f"Invalid boolean for run-config key '{key}': {value!r}. Use true/false."
    )


@dataclass(frozen=True)
class AblationFlags:
    enable_expansion: bool
    enable_incorporation: bool
    enable_kd: bool
    fl_algorithm: str
    proximal_mu: float  # effective value: 0.0 unless fl_algorithm == "fedprox"
    ce_local_classes: bool = False
    proto_prepass: bool = False
    proto_postpass: bool = False
    kd_scale_mode: str = "const"

    def as_dict(self) -> dict:
        return asdict(self)

    def describe(self) -> str:
        parts = [
            f"fl-algorithm={self.fl_algorithm}"
            + (f"(mu={self.proximal_mu})" if self.fl_algorithm == "fedprox" else ""),
            f"kd={'on' if self.enable_kd else 'off'}",
            f"expansion={'on' if self.enable_expansion else 'off'}",
            f"incorporation={'on' if self.enable_incorporation else 'off'}",
        ]
        # Only listed when enabled, so the default output stays short.
        if self.ce_local_classes:
            parts.append("ce-local-classes=on")
        if self.proto_prepass:
            parts.append("proto-prepass=on")
        if self.proto_postpass:
            parts.append("proto-postpass=on")
        if self.kd_scale_mode != "const":
            parts.append(f"kd-scale-mode={self.kd_scale_mode}")
        return " | ".join(parts)


def resolve_ablation_flags(run_config: Mapping[str, Any]) -> AblationFlags:
    expansion = as_bool(run_config.get("enable-expansion", True), "enable-expansion")
    incorporation = as_bool(
        run_config.get("enable-incorporation", False), "enable-incorporation"
    )
    kd = as_bool(run_config.get("enable-kd", True), "enable-kd")

    algorithm = str(run_config.get("fl-algorithm", "fedavg")).strip().lower()
    if algorithm not in VALID_FL_ALGORITHMS:
        raise ValueError(
            f"Unknown fl-algorithm '{algorithm}'. Expected one of {VALID_FL_ALGORITHMS}."
        )
    if incorporation and not expansion:
        raise ValueError(
            "enable-incorporation=true requires enable-expansion=true: candidates are the "
            "clients' local extractors, which do not exist when expansion is off."
        )

    kd_scale_mode = str(run_config.get("kd-scale-mode", "const")).strip().lower()
    if kd_scale_mode not in VALID_KD_SCALE_MODES:
        raise ValueError(
            f"Unknown kd-scale-mode '{kd_scale_mode}'. Expected one of {VALID_KD_SCALE_MODES}."
        )

    mu = float(run_config.get("proximal-mu", 0.0))
    if algorithm == "fedprox":
        if mu <= 0.0:
            raise ValueError(
                f"fl-algorithm=fedprox requires proximal-mu > 0 (got {mu}); with mu=0 "
                "FedProx is just FedAvg."
            )
    else:
        mu = 0.0

    return AblationFlags(
        enable_expansion=expansion,
        enable_incorporation=incorporation,
        enable_kd=kd,
        fl_algorithm=algorithm,
        proximal_mu=mu,
        ce_local_classes=as_bool(
            run_config.get("ce-local-classes", False), "ce-local-classes"
        ),
        proto_prepass=as_bool(run_config.get("proto-prepass", False), "proto-prepass"),
        proto_postpass=as_bool(
            run_config.get("proto-postpass", False), "proto-postpass"
        ),
        kd_scale_mode=kd_scale_mode,
    )
