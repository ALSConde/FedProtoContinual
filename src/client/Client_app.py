"""Flower ClientApp of the federated Class-IL framework.

Round flow (train):
    1. rebuild the model: global arrays + incorporated blocks from the server, and the client's
       private state (own extractors, classifier with its local prototypes) from context.state;
    2. grow the local branch by one extractor when a new class step brings classes the local
       branch does not own yet (StepExpansionPolicy);
    3. local training (ClientTask.train_fn) with the shared-embedding KD teacher;
    4. reply: shared arrays, prototype statistics of the shared embedding, statistics of the
       incorporated blocks and, when due, a candidate for incorporation.
evaluate: accuracy with the client's full model and with the shared part only; in a vote round,
the client votes on the candidate block (vote_on_der_block).
"""

import copy
import io
import pickle
import random
from typing import Optional

import numpy as np
import torch
from flwr.app import (
    ArrayRecord,
    ConfigRecord,
    Context,
    Message,
    MetricRecord,
    RecordDict,
)
from flwr.clientapp import ClientApp

from src.client.StepExpansionPolicy import StepExpansionPolicy
from src.model.Models import FCLModel
from src.model.layers.PrototypeMemory import PrototypeMemory
from src.utils.ablation import AblationFlags, as_bool, resolve_ablation_flags
from .ClientTask import (
    _device_batches,
    collect_global_block_stats,
    collect_prototype_stats,
    compute_interference,
    compute_old_prototype_drift,
    der_block_quality,
    test_fn,
    train_fn,
    vote_on_der_block,
)
from ..utils.data.utd_mahd_dataset import (
    classes_in_current_step,
    classes_seen_until_round,
    current_step_index,
    load_data,
    parse_int_list_config,
    resolve_classes_per_step,
    resolve_dirichlet_mode,
    schedule_from_config,
)

app = ClientApp()


_LOCAL_STATE_KEY = "local_modules"
_KD_TEACHER_SNAPSHOT_KEY = "kd_teacher_snapshot"
_KD_TEACHER_MARKER_KEY = "kd_teacher_marker"  # class-count or block index


def _build_model(context: Context) -> FCLModel:
    model = FCLModel(
        input_dim=int(context.run_config["input-dim"]),
        hidden_dim=int(context.run_config["hidden-dim"]),
        d_hat_global=int(context.run_config["d-hat-global"]),
        der_block_dim=int(context.run_config.get("der-block-dim", 32)),
        der_max_modules=int(context.run_config.get("der-max-modules", 4)),
    )
    model.classifier.score_mode = str(context.run_config.get("der-score", "z"))
    model.classifier.typ_temp = float(context.run_config.get("der-score-temp", 3.0))
    shared_weight = (
        str(context.run_config.get("der-shared-weight", "auto")).strip().lower()
    )
    if shared_weight == "auto":
        # Class-IL: the old classes' prototypes in the shared block go stale (it keeps being
        # trained on the new classes only), so it stays out of the score; otherwise every class
        # is refreshed all the time and the block counts like any other.
        scenario = str(context.run_config.get("training-scenario", "federated")).lower()
        shared_weight = "0.0" if scenario == "class-incremental" else "1.0"
    model.classifier.shared_weight = float(shared_weight)
    return model


def _param_metrics(model: FCLModel, base_total: int) -> dict:
    """Parameter counters reported to the server every round.

    params_base               : architecture with NO local extractor (fresh model)
    params_total              : what this client runs (base + own extractors + global blocks)
    params_expansion_overhead : params_total - params_base
    params_der_local          : the client's own extractors (never leave the client)
    params_global_der         : incorporated blocks (shared by every client)
    """
    report = model.parameter_report()
    return {
        "params_total": report["total"],
        "params_base": base_total,
        "params_expansion_overhead": report["total"] - base_total,
        "params_shared": report["shared"],
        "params_der_local": report["der_branch"],
        "params_global_der": report["global_der"],
    }


def _der_metrics(model: FCLModel, expanded: bool) -> dict:
    """Fixed key set (Flower skips aggregation when clients report different keys)."""
    return {
        "der_modules": float(model.der_branch.num_modules),
        "der_expanded": float(expanded),
        "der_params": float(model.der_branch.num_parameters()),
    }


def _load_local_state(context: Context, model: FCLModel, device: torch.device) -> set:
    """Restore the client's private state; returns the classes it knows prototypes of."""
    if _LOCAL_STATE_KEY not in context.state:
        return set()
    blob = context.state[_LOCAL_STATE_KEY]["blob"]
    if not isinstance(blob, bytes):
        raise ValueError(f"Expected bytes for local state blob, got {type(blob)}")
    bundle = torch.load(io.BytesIO(blob), map_location=device, weights_only=False)
    model.classifier = bundle["classifier"].to(device)
    if "der_branch" in bundle:
        model.der_branch.load_state(bundle["der_branch"], device=device)
    model.der_newest_step = bundle.get("der_newest_step")
    model.der_rounds_trained = int(bundle.get("der_rounds_trained", 0))
    model.der_proposed = int(bundle.get("der_proposed", 0))
    model.sync_global_classifier_blocks()
    return bundle["known_consolidated"]


def _save_local_state(
    context: Context, model: FCLModel, known_consolidated: set
) -> None:
    bundle = {
        "classifier": model.classifier,
        "known_consolidated": known_consolidated,
        "der_branch": model.der_branch.export_state(),
        "der_newest_step": getattr(model, "der_newest_step", None),
        "der_rounds_trained": int(getattr(model, "der_rounds_trained", 0)),
        "der_proposed": int(getattr(model, "der_proposed", 0)),
    }
    buffer = io.BytesIO()
    torch.save(bundle, buffer)
    context.state[_LOCAL_STATE_KEY] = ConfigRecord({"blob": buffer.getvalue()})


# ---------------------------------------------------------------------------------------
# KD teacher: snapshot of the shared embedding at the start of a class step (or block)
# ---------------------------------------------------------------------------------------


def _snapshot_global_branch(context: Context, model: FCLModel) -> None:
    buffer = io.BytesIO()
    torch.save(
        {
            "feature_extractor": model.feature_extractor,
            "adapter_global": model.adapter_global,
        },
        buffer,
    )
    context.state[_KD_TEACHER_SNAPSHOT_KEY] = ConfigRecord({"blob": buffer.getvalue()})


def _load_kd_teacher_embed_fn(context: Context, device: torch.device):
    if _KD_TEACHER_SNAPSHOT_KEY not in context.state:
        return None
    blob = context.state[_KD_TEACHER_SNAPSHOT_KEY]["blob"]
    bundle = torch.load(io.BytesIO(blob), map_location=device, weights_only=False)
    frozen_fe = bundle["feature_extractor"].to(device)
    frozen_ag = bundle["adapter_global"].to(device)
    for module in (frozen_fe, frozen_ag):
        module.eval()
        for p in module.parameters():
            p.requires_grad_(False)

    def _embed_global(x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            return frozen_ag(frozen_fe(x))

    return _embed_global


def _resolve_kd_teacher(
    context: Context,
    model: FCLModel,
    current_round: int,
    lambda_kd: float,
    device: torch.device,
):
    """(lambda_kd, teacher). KD stays off until there is something old to distill against.
    Class-incremental: the teacher is refreshed when the number of classes seen grows.
    Otherwise it is refreshed every `kd-refresh-rounds` rounds."""
    num_classes = _current_num_classes_seen(context, current_round)

    if num_classes is None:
        refresh_every = int(context.run_config.get("kd-refresh-rounds", 10))
        block_idx = (current_round - 1) // refresh_every
        last_block = (
            int(context.state[_KD_TEACHER_MARKER_KEY]["n"])
            if _KD_TEACHER_MARKER_KEY in context.state
            else None
        )
        if last_block is None:
            context.state[_KD_TEACHER_MARKER_KEY] = ConfigRecord({"n": block_idx})
            return 0.0, None
        if block_idx > last_block:
            _snapshot_global_branch(context, model)
            context.state[_KD_TEACHER_MARKER_KEY] = ConfigRecord({"n": block_idx})
        return lambda_kd, _load_kd_teacher_embed_fn(context, device)

    last_num_classes = (
        int(context.state[_KD_TEACHER_MARKER_KEY]["n"])
        if _KD_TEACHER_MARKER_KEY in context.state
        else None
    )
    if last_num_classes is None:
        # First step: no old-class knowledge exists yet, so KD stays off.
        context.state[_KD_TEACHER_MARKER_KEY] = ConfigRecord({"n": num_classes})
        return 0.0, None
    if num_classes > last_num_classes:
        _snapshot_global_branch(context, model)
        context.state[_KD_TEACHER_MARKER_KEY] = ConfigRecord({"n": num_classes})
    return lambda_kd, _load_kd_teacher_embed_fn(context, device)


def _seed_everything(base_seed: int, partition_id: int, current_round: int) -> None:
    local_seed = (base_seed * 1_000_003 + partition_id * 9_973 + current_round) % (
        2**31 - 1
    )
    random.seed(local_seed)
    np.random.seed(local_seed % (2**32 - 1))
    torch.manual_seed(local_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(local_seed)


def _resolve_proximal_mu(config: ConfigRecord, flags: AblationFlags) -> float:
    """FedProx weight for this round; 0.0 (no proximal term) under FedAvg.

    Flower's FedProx strategy injects "proximal-mu" into the train config, so the
    server value wins when present; flags.proximal_mu is the run-config fallback.
    """
    if flags.fl_algorithm != "fedprox":
        return 0.0
    return (
        float(config["proximal-mu"]) if "proximal-mu" in config else flags.proximal_mu
    )


def _apply_global_der_topology(model: FCLModel, config: ConfigRecord) -> None:
    if "global_der_topology" in config:
        model.load_global_der_topology(pickle.loads(config["global_der_topology"]))


def _load_global_prototypes(
    model: FCLModel, config: ConfigRecord, known_consolidated: set
) -> None:
    if "global_prototypes" in config:
        mu_global, class_ids = pickle.loads(config["global_prototypes"])
        model.classifier.update_from_global(mu_global, class_ids)
        known_consolidated.update([int(c) for c in class_ids.tolist()])
    if "global_block_prototypes" in config:
        clf = model.classifier
        for g, (mu_g, ids_g) in pickle.loads(config["global_block_prototypes"]).items():
            if g < len(clf.global_dims):
                clf.set_global_block_prototypes(g, mu_g, ids_g)


def _load_client_data(msg: Message, context: Context, seen_eval: bool = False):
    partition_id = int(context.node_config["partition-id"])
    num_partitions = int(context.node_config["num-partitions"])

    current_round = int(msg.content["config"].get("server_round", 1))

    scenario = str(context.run_config.get("training-scenario", "federated")).lower()
    raw_classes_per_step = context.run_config.get("classes-per-step", None)
    if raw_classes_per_step is not None:
        raw_classes_per_step = int(raw_classes_per_step)
    classes_per_step = resolve_classes_per_step(scenario, raw_classes_per_step)

    raw_dirichlet_mode = str(context.run_config.get("dirichlet-mode", "static")).lower()
    dirichlet_mode = resolve_dirichlet_mode(scenario, raw_dirichlet_mode)

    held_out_subjects = parse_int_list_config(
        context.run_config.get("server-eval-subjects")
    )

    return (
        load_data(
            partition_id,
            num_partitions,
            root=str(context.run_config["data-root"]),
            window_size=int(context.run_config["window-size"]),
            stride=int(context.run_config["stride"]),
            dirichlet_alpha=float(context.run_config["dirichlet-alpha"]),
            batch_size=int(context.run_config["batch-size"]),
            current_round=current_round,
            classes_per_step=classes_per_step,
            rounds_per_step=int(context.run_config.get("rounds-per-step", 1)),
            num_classes_total=(
                int(context.run_config["num-classes-total"])
                if "num-classes-total" in context.run_config
                else None
            ),
            dirichlet_mode=dirichlet_mode,
            held_out_subjects=held_out_subjects,
            partition_mode=str(context.run_config.get("partition-mode", "subject")),
            val_split=str(context.run_config.get("val-split", "recording")),
            class_retention=str(context.run_config.get("class-retention", "dirichlet"))
            .strip()
            .lower(),
            seed=int(context.run_config.get("seed", 0)),
            class_order=(
                [
                    c
                    for step in schedule_from_config(
                        context.run_config,
                        int(context.run_config["num-classes-total"]),
                        classes_per_step,
                    )
                    for c in step
                ]
                if classes_per_step is not None
                and "num-classes-total" in context.run_config
                else None
            ),
            seen_eval=seen_eval,
        ),
        partition_id,
    )


def _current_num_classes_seen(context: Context, current_round: int) -> Optional[int]:
    scenario = str(context.run_config.get("training-scenario", "federated")).lower()

    raw_classes_per_step = context.run_config.get("classes-per-step", None)
    if raw_classes_per_step is None:
        return None

    classes_per_step = resolve_classes_per_step(scenario, int(raw_classes_per_step))
    if classes_per_step is None:
        return None

    num_classes_total = int(context.run_config["num-classes-total"])
    schedule = schedule_from_config(
        context.run_config, num_classes_total, classes_per_step
    )
    rounds_per_step = int(context.run_config.get("rounds-per-step", 1))
    return len(classes_seen_until_round(current_round, rounds_per_step, schedule))


def _der_step_id(context: Context, current_round: int) -> int:
    """Class step the round belongs to (one local module per step). Without a class
    schedule, `der-module-rounds` rounds make a step."""
    scenario = str(context.run_config.get("training-scenario", "federated")).lower()
    raw = context.run_config.get("classes-per-step", None)
    classes_per_step = resolve_classes_per_step(
        scenario, int(raw) if raw is not None else None
    )
    rps = int(context.run_config.get("rounds-per-step", 1))
    if classes_per_step is None:
        return (max(current_round, 1) - 1) // int(
            context.run_config.get("der-module-rounds", 10)
        )
    schedule = schedule_from_config(
        context.run_config,
        int(context.run_config["num-classes-total"]),
        classes_per_step,
    )
    return current_step_index(current_round, rps, schedule)


def _der_expand(
    context: Context,
    model: FCLModel,
    train_loader,
    local_class_ids: set,
    known_consolidated: set,
    current_round: int,
    device: torch.device,
    enable_expansion: bool,
) -> tuple[bool, str]:
    """Step-gated growth of the local DER branch (see StepExpansionPolicy)."""
    clf = model.classifier
    if clf.num_classes == 0:
        return False, "no_classes"
    owned = clf.locally_owned()
    unowned = [c for c in local_class_ids if c >= clf.num_classes or not bool(owned[c])]
    step_id = _der_step_id(context, current_round)
    policy = StepExpansionPolicy(
        max_modules=int(context.run_config.get("der-max-modules", 4)),
        base_width=int(context.run_config.get("der-block-dim", 32)),
        max_width_mult=float(context.run_config.get("der-width-mult", 1.0)),
        interference_floor=float(context.run_config.get("interference-floor", 0.5)),
    )
    interference = (
        compute_interference(model, train_loader, known_consolidated, device)
        if policy.max_width_mult > 1.0
        else None
    )
    decision = policy.decide(
        num_modules=model.der_branch.num_modules,
        newest_step=getattr(model, "der_newest_step", None),
        step_id=step_id,
        num_unowned_local_classes=len(unowned),
        interference=interference,
    )
    if not (decision.expand and enable_expansion):
        return False, decision.reason
    model.der_branch.add_modules(decision.width)
    clf.add_local_block(decision.width)
    model.der_newest_step = step_id
    model.der_rounds_trained = 0
    return True, decision.reason


def _der_candidate(
    context: Context,
    model: FCLModel,
    batches: list,
    local_ids: list,
    config: ConfigRecord,
) -> Optional[dict]:
    """Proposal of the newest local extractor for incorporation (at most once per module,
    after it has been trained for `der-propose-min-rounds` rounds, never while the server
    is already handling a candidate or the global budget is full)."""
    if config.get("candidacy_locked", False):
        return None
    n = model.der_branch.num_modules
    if n == 0 or int(getattr(model, "der_proposed", 0)) >= n:
        return None
    if int(getattr(model, "der_rounds_trained", 0)) < int(
        context.run_config.get("der-propose-min-rounds", 2)
    ):
        return None
    quality = der_block_quality(model, batches, local_ids)
    if quality < float(context.run_config.get("der-propose-min-quality", 0.0)):
        return None
    module = model.der_branch.extractors[-1]
    buf = io.BytesIO()
    torch.save(
        {
            "width": int(model.der_branch.block_dims[-1]),
            "state": {k: v.detach().cpu() for k, v in module.state_dict().items()},
        },
        buf,
    )
    model.der_proposed = n
    print(f"[client der proposes module {n} (quality={quality:.3f})]")
    return {
        "propose_der": True,
        "candidate_der": buf.getvalue(),
        "candidate_quality": float(quality),
    }


def _handle_der_vote_round(
    msg: Message,
    context: Context,
    model: FCLModel,
    device: torch.device,
) -> Message:
    config = msg.content["config"]
    own = int(context.node_config["partition-id"])
    proposer = int(config.get("candidate_partition_id", -1))
    (train_loader, valloader, _), _ = _load_client_data(msg, context)
    n = len(valloader.dataset)
    if n > 0:
        eval_loss, eval_acc = test_fn(model, valloader, device)
        _, eval_acc_global = test_fn(model, valloader, device, branch="global")
    else:
        eval_loss = eval_acc = eval_acc_global = 0.0
    out = {
        "eval_loss": eval_loss,
        "eval_acc": eval_acc,
        "eval_acc_global": eval_acc_global,
        "num-examples": n,
        "der_vote": 0.0,
        "der_voter": 0.0,
        "acc_before": 0.0,
        "acc_after": 0.0,
    }
    if own != proposer and n > 0:
        candidate = torch.load(
            io.BytesIO(config["candidate_der"]), map_location=device, weights_only=False
        )
        batches = _device_batches(
            train_loader, device, max_classes=model.classifier.num_classes
        )
        vote, before, after = vote_on_der_block(
            model,
            candidate,
            batches,
            valloader,
            device,
            float(context.run_config.get("vote-margin", 0.03)),
        )
        out.update(der_vote=vote, der_voter=1.0, acc_before=before, acc_after=after)
    return Message(content=RecordDict({"metrics": MetricRecord(out)}), reply_to=msg)


@app.train()
def train(msg: Message, context: Context) -> Message:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    partition_id = int(context.node_config["partition-id"])
    config = msg.content["config"]
    current_round = int(config.get("server_round", 1))
    base_seed = int(context.run_config.get("seed", 0))
    _seed_everything(base_seed, partition_id, current_round)
    flags = resolve_ablation_flags(context.run_config)

    model = _build_model(context)
    base_params_total = model.parameter_report()["total"]  # no local extractor yet
    model.to(device)
    _apply_global_der_topology(model, config)
    model.set_global_arrays(msg.content["arrays"].to_torch_state_dict())
    model.to(device)

    known_consolidated = _load_local_state(context, model, device)
    model.to(device)
    _load_global_prototypes(model, config, known_consolidated=known_consolidated)

    (train_loader, _, _), partition_id = _load_client_data(msg, context)

    if len(train_loader.dataset) == 0:
        content = RecordDict(
            {
                "arrays": ArrayRecord(model.get_global_arrays()),
                "metrics": MetricRecord(
                    {
                        "train_loss": 0.0,
                        "num-examples": 0,
                        **_der_metrics(model, False),
                        "classifier_scale": float(model.classifier.scale.detach()),
                        **_param_metrics(model, base_params_total),
                    }
                ),
                "config": ConfigRecord({"proto_stats": pickle.dumps((None, None, []))}),
            }
        )
        return Message(content=content, reply_to=msg)

    new_class_ids, local_class_ids = set(), set()
    for _, c in train_loader:
        for unique_class in c.unique():
            cid = int(unique_class.item())
            local_class_ids.add(cid)
            if cid not in known_consolidated:
                new_class_ids.add(cid)

    if new_class_ids:
        required_num_classes = max(model.classifier.num_classes, max(new_class_ids) + 1)
        if required_num_classes > model.classifier.num_classes:
            model.classifier._expand(required_num_classes)

    der_expanded, der_reason = _der_expand(
        context,
        model,
        train_loader,
        local_class_ids,
        known_consolidated,
        current_round,
        device,
        flags.enable_expansion,
    )
    model.to(device)
    print(
        f"[client {partition_id} der: modules={model.der_branch.num_modules} "
        f"expanded={der_expanded} ({der_reason})]"
    )

    memory = PrototypeMemory(
        embedding_dim=int(context.run_config["hidden-dim"]),
        num_classes=max(model.classifier.num_classes, 1),
        device=device,
    )

    if flags.enable_kd:
        lambda_kd, frozen_embed_fn = _resolve_kd_teacher(
            context,
            model,
            current_round,
            float(context.run_config.get("lambda-kd", 0.5)),
            device,
        )
    else:
        lambda_kd, frozen_embed_fn = 0.0, None

    drift_comp = as_bool(context.run_config.get("drift-comp", False), "drift-comp")
    start_model = (
        # the model as received (before this round's training): the reference for the drift
        copy.deepcopy(model).to(device).eval()
        if drift_comp and known_consolidated
        else None
    )
    train_loss = train_fn(
        model,
        train_loader,
        memory,
        epochs=int(context.run_config["local-epochs"]),
        lr=float(config["lr"]),
        device=device,
        known_consolidated=known_consolidated,
        lambda_proto=float(context.run_config.get("lambda-proto", 1.0)),
        lambda_kd=lambda_kd,
        kd_mode=str(context.run_config.get("kd-mode", "kl")),
        kd_temperature=float(context.run_config.get("kd-temperature", 2.0)),
        frozen_embed_fn=frozen_embed_fn,
        proximal_mu=_resolve_proximal_mu(config, flags),
        local_class_ids=sorted(local_class_ids) if flags.ce_local_classes else None,
        proto_prepass=flags.proto_prepass,
        lr_scales={
            "extractor": float(context.run_config.get("lr-scale-extractor", 1.0)),
            "adapter_global": float(
                context.run_config.get("lr-scale-adapter-global", 1.0)
            ),
            "local": float(context.run_config.get("lr-scale-local", 1.0)),
        },
        kd_scale_mode=flags.kd_scale_mode,
        kd_logit_scale=float(context.run_config.get("kd-logit-scale", 1.0)),
        prd_reduction=str(context.run_config.get("prd-reduction", "sum")),
        prd_weight=float(context.run_config.get("prd-weight", 1.0)),
        der_cfg=dict(
            lambda_aux=float(context.run_config.get("der-lambda-aux", 0.0)),
            lambda_margin=float(context.run_config.get("der-lambda-margin", 0.0)),
            margin=float(context.run_config.get("der-margin", 4.0)),
            lambda_shared_ce=float(context.run_config.get("der-lambda-shared-ce", 1.0)),
        ),
    )

    if flags.proto_postpass:
        # Statistics of the trained model (eval mode) replace the ones accumulated while
        # the weights were still changing; same format, so the server is unaffected.
        collect_prototype_stats(model, train_loader, memory, device)

    sum_h, counts, class_ids = memory.get_stats()
    memory.reset()

    model.der_rounds_trained = int(getattr(model, "der_rounds_trained", 0)) + 1
    batches = _device_batches(train_loader, device, max_classes=memory.num_classes)
    gblock_stats = collect_global_block_stats(model, batches, sorted(local_class_ids))
    der_proposal = None
    if flags.enable_incorporation:
        der_proposal = _der_candidate(
            context, model, batches, sorted(local_class_ids), config
        )

    _save_local_state(context, model, known_consolidated)

    config_reply_data = {"proto_stats": pickle.dumps((sum_h, counts, class_ids))}
    if gblock_stats:
        config_reply_data["gblock_stats"] = pickle.dumps(gblock_stats)
    if der_proposal is not None:
        config_reply_data.update(der_proposal)
        config_reply_data["candidate_partition_id"] = partition_id

    dc_metrics: dict = {}
    if drift_comp:
        drift = (
            compute_old_prototype_drift(
                model,
                start_model,
                train_loader,
                device,
                known_consolidated,
                float(context.run_config.get("drift-comp-sigma", 1.0)),
            )
            if start_model is not None
            else None
        )
        if drift is not None:
            config_reply_data["old_proto_drift"] = pickle.dumps(drift)
        ids_d, sum_d, mass_d = drift if drift is not None else (None, None, None)
        # constant key set across clients (Flower skips aggregation otherwise)
        dc_metrics = {
            "dc_old_classes": float(len(ids_d)) if drift is not None else 0.0,
            "dc_drift_rel": (
                float(
                    (
                        (sum_d / mass_d.clamp_min(1e-12).unsqueeze(1)).norm(dim=1)
                        / model.classifier.prototypes[ids_d].cpu().norm(dim=1)
                    ).mean()
                )
                if drift is not None
                else 0.0
            ),
            "dc_mass_mean": float(mass_d.mean()) if drift is not None else 0.0,
        }

    content = RecordDict(
        {
            "arrays": ArrayRecord(model.get_global_arrays()),
            "metrics": MetricRecord(
                {
                    "train_loss": train_loss,
                    "num-examples": len(train_loader.dataset),
                    **_der_metrics(model, der_expanded),
                    **dc_metrics,
                    # local, learned per client (never aggregated)
                    "classifier_scale": float(model.classifier.scale.detach()),
                    **_param_metrics(model, base_params_total),
                }
            ),
            "config": ConfigRecord(config_reply_data),
        }
    )
    return Message(content=content, reply_to=msg)


_RETENTION_KEYS = (
    "eval_seen_acc",
    "eval_seen_acc_global",
    "eval_old_acc",
    "eval_old_acc_global",
    "eval_new_acc",
    "eval_new_acc_global",
    "eval_seen_n",
    "eval_old_n",
    "eval_new_n",
    "eval_seen_classes",
)
_retention_skip_reported = False


def _retention_supported(context: Context) -> tuple[bool, str]:
    rc = context.run_config
    if not as_bool(rc.get("client-eval-seen", True), "client-eval-seen"):
        return False, "client-eval-seen=false"
    scenario = str(rc.get("training-scenario", "federated")).lower()
    if (
        resolve_classes_per_step(
            scenario,
            (
                int(rc["classes-per-step"])
                if rc.get("classes-per-step") is not None
                else None
            ),
        )
        is None
    ):
        return False, "not a class-incremental scenario"
    if str(rc.get("val-split", "recording")).lower() != "recording":
        return False, "val-split must be 'recording'"
    if str(rc.get("class-retention", "dirichlet")).lower() == "dirichlet":
        return False, "class-retention must be 'none'"
    return True, ""


def _retention_metrics(
    msg: Message, context: Context, model: FCLModel, device: torch.device
) -> dict:
    """Accuracy of THIS client on every class seen so far, on its own held-out recordings.

    The validation set the client normally reports covers only the classes of the current
    step (the class schedule is applied before the train/val split), so it says nothing about
    retention. Here the same per-class recording split is evaluated on all classes seen up to
    the current round, never on a recording the client trained on. Reported twice: with the
    client's full model (shared + incorporated + own extractors) and with the shared part only,
    for all seen classes, for the OLD ones (earlier steps) and for the NEW ones (current step).
    Each accuracy comes with its sample count so the server can weight it correctly."""
    global _retention_skip_reported
    empty = {k: 0.0 for k in _RETENTION_KEYS}
    ok, why = _retention_supported(context)
    if not ok:
        if not _retention_skip_reported:
            print(f"[retention eval off: {why}]")
            _retention_skip_reported = True
        return empty

    (_, val_loader, present), _ = _load_client_data(msg, context, seen_eval=True)
    if len(val_loader.dataset) == 0:
        return empty

    current_round = int(msg.content["config"].get("server_round", 1))
    schedule = schedule_from_config(
        context.run_config,
        int(context.run_config["num-classes-total"]),
        int(context.run_config["classes-per-step"]),
    )
    current = set(
        classes_in_current_step(
            current_round, int(context.run_config.get("rounds-per-step", 1)), schedule
        )
    )

    model.eval()
    hits = {b: [] for b in ("local", "global")}
    labels = []
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.to(device), y.to(device)
            for branch in hits:
                hits[branch].append(model.predict_logits(x, branch).argmax(1) == y)
            labels.append(y)
    y_all = torch.cat(labels)
    is_new = torch.tensor(
        [int(c) in current for c in y_all.tolist()], device=y_all.device
    )
    out = dict(empty)
    for branch, suffix in (("local", ""), ("global", "_global")):
        ok_all = torch.cat(hits[branch]).float()
        out[f"eval_seen_acc{suffix}"] = float(ok_all.mean())
        out[f"eval_new_acc{suffix}"] = (
            float(ok_all[is_new].mean()) if bool(is_new.any()) else 0.0
        )
        out[f"eval_old_acc{suffix}"] = (
            float(ok_all[~is_new].mean()) if bool((~is_new).any()) else 0.0
        )
    out["eval_seen_n"] = float(len(y_all))
    out["eval_new_n"] = float(is_new.sum())
    out["eval_old_n"] = float((~is_new).sum())
    out["eval_seen_classes"] = float(len(present))
    return out


@app.evaluate()
def evaluate(msg: Message, context: Context) -> Message:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    config = msg.content["config"]
    partition_id = int(context.node_config["partition-id"])
    current_round = int(config.get("server_round", 1))
    base_seed = int(context.run_config.get("seed", 0))
    _seed_everything(base_seed, partition_id, current_round)

    model = _build_model(context)
    model.to(device)
    _apply_global_der_topology(model, config)
    model.set_global_arrays(msg.content["arrays"].to_torch_state_dict())
    model.to(device)

    known_consolidated = _load_local_state(context, model, device)
    model.to(device)
    _load_global_prototypes(model, config, known_consolidated=known_consolidated)

    if config.get("vote_round", False):
        return _handle_der_vote_round(msg, context, model, device)

    (_, valloader, _), _ = _load_client_data(msg, context)
    retention = _retention_metrics(msg, context, model, device)
    if len(valloader.dataset) == 0:
        metrics = {
            "eval_loss": 0.0,
            "eval_acc": 0.0,
            "eval_acc_global": 0.0,
            "num-examples": 0,
        }
    else:
        eval_loss, eval_acc = test_fn(model, valloader, device)
        _, eval_acc_global = test_fn(model, valloader, device, branch="global")
        metrics = {
            "eval_loss": eval_loss,
            "eval_acc": eval_acc,
            "eval_acc_global": eval_acc_global,
            "num-examples": len(valloader.dataset),
        }
    metrics.update(retention)
    return Message(content=RecordDict({"metrics": MetricRecord(metrics)}), reply_to=msg)
