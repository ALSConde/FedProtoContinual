"""Client-side training and evaluation of the DER-like local branch.

One training step (`_der_train_step`) serves every configuration: with no local extractor yet
it reduces to the shared-branch objective (prototype CE + alignment + KD).

    L = CE(scores over all classes)           scores = mean over the blocks a class OWNS
      + lambda_shared_ce * CE(shared-only scores)   the shared branch must work on its own
      + lambda_proto  * L_proto(h_shared)     shared embedding vs the server prototypes
      + lambda_aux    * L_aux(z_newest)       newest block separates this step's classes
      + lambda_margin * L_margin(scores)      true class beats the hardest OLD class
      + lambda_kd     * KD(h_shared, teacher) shared branch stays close to the round start
      [+ mu/2 ||w - w_round_start||^2]        FedProx
"""

from typing import Callable, Mapping, Optional, Sequence

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.model.Models import FCLModel
from src.model.layers.PrototypeMemory import PrototypeMemory
from src.utils.losses.Losses import (
    distillation_loss,
    distillation_loss_kl,
    prototype_alignment_loss,
)
from src.utils.losses.PrototypeLosses import relation_distillation_loss
from src.utils.losses.RetentionLosses import block_aux_loss, old_margin_loss

VALID_KD_MODES = ("kl", "embedding_mse", "prd", "kl+prd")
_LR_SCALE_KEYS = ("extractor", "adapter_global", "local")


def _device_batches(
    loader: DataLoader, device: torch.device, max_classes: Optional[int] = None
):
    """Same batches, in the same order, as iterating `loader`, but moved to `device`
    with ONE host->device copy per tensor instead of one per batch (every pageable
    copy synchronises the stream, which is very slow when the GPU is shared)."""
    xs, ys, sizes = [], [], []
    for x, y in loader:
        xs.append(x)
        ys.append(y)
        sizes.append(len(y))
    if not xs:
        return []
    X, Y = torch.cat(xs), torch.cat(ys)  # still on CPU: this check costs no GPU sync
    if max_classes is not None and int(Y.max()) >= max_classes:
        raise ValueError(
            f"label {int(Y.max())} >= {max_classes} classes: expand the classifier and "
            "the prototype memory before training"
        )
    X, Y = X.to(device), Y.to(device)
    out, i = [], 0
    for n in sizes:
        out.append((X[i : i + n], Y[i : i + n]))
        i += n
    return out


def _build_ce_index(
    local_class_ids: Optional[Sequence[int]], num_classes: int, device: torch.device
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Index tensors that restrict the cross-entropy to the classes present in the
    client's local data (flag ce-local-classes).

    Returns (ids, remap): `ids` are the kept logit columns, `remap` maps a global class
    id to its position among them (-1 for classes that are not kept). None means the CE
    is computed over every class, as before. Inference is unaffected: the classifier
    still scores every seen prototype, since no task identity exists at test time.
    """
    if local_class_ids is None:
        return None
    ids = sorted({int(c) for c in local_class_ids})
    if not ids:
        return None
    if ids[-1] >= num_classes:
        raise ValueError(
            f"local class id {ids[-1]} >= classifier size {num_classes}: expand the "
            "classifier before building the CE class index"
        )
    ids_t = torch.tensor(ids, dtype=torch.long, device=device)
    remap = torch.full((num_classes,), -1, dtype=torch.long, device=device)
    remap[ids_t] = torch.arange(len(ids), dtype=torch.long, device=device)
    return ids_t, remap


def _class_ce(
    logits: torch.Tensor,
    y: torch.Tensor,
    ce_index: Optional[tuple[torch.Tensor, torch.Tensor]],
) -> torch.Tensor:
    if ce_index is None:
        return F.cross_entropy(logits, y)
    ids, remap = ce_index
    return F.cross_entropy(logits.index_select(1, ids), remap[y])


@torch.no_grad()
def provisional_prototypes(
    model: FCLModel,
    loader: DataLoader,
    device: torch.device,
    known_consolidated: set,
) -> list[int]:
    """Pre-training pass (flag proto-prepass).

    Classes that have no server prototype yet (first round of a class) sit at zero in the
    classifier, so their logits are constant and the CE gives no usable signal. This
    pass embeds the local data with the model received for the round (eval mode, no
    gradient) and writes the per-class mean of the shared embedding, the same quantity
    the server aggregates, into the LOCAL classifier only. Nothing is sent to the
    server, the classes are not added to `known_consolidated` (so L_proto still treats
    them as new), and the values are overwritten when the server's prototypes arrive.
    Returns the class ids that received a provisional prototype.
    """
    model.to(device)
    num_classes = model.classifier.num_classes
    if num_classes == 0:
        return []
    was_training = model.training
    model.eval()
    try:
        sums = torch.zeros(num_classes, model.classifier.embedding_dim, device=device)
        counts = torch.zeros(num_classes, device=device)
        for x, y in _device_batches(loader, device, max_classes=num_classes):
            h_shared = model.embed(x)
            sums.index_add_(0, y, h_shared.to(sums.dtype))
            counts.index_add_(0, y, torch.ones(len(y), device=device))
        ids = [
            c
            for c in torch.nonzero(counts > 0).flatten().tolist()
            if c not in known_consolidated
        ]
        if ids:
            idx = torch.tensor(ids, dtype=torch.long, device=device)
            protos = model.classifier.prototypes
            protos[idx] = (sums[idx] / counts[idx].unsqueeze(1)).to(protos.dtype)
        return ids
    finally:
        model.train(was_training)


@torch.no_grad()
def collect_prototype_stats(
    model: FCLModel,
    loader: DataLoader,
    memory: PrototypeMemory,
    device: torch.device,
) -> None:
    """Post-training pass (flag proto-postpass).

    Replaces the statistics accumulated during training (a mix of embeddings from a model
    that kept changing, in train mode) with statistics of the trained model in eval mode,
    which is the model the client actually returns. The sums stay un-normalised and the
    counts exact, so the server-side aggregation is unchanged.
    """
    model.to(device)
    was_training = model.training
    model.eval()
    try:
        memory.expand(model.classifier.num_classes)
        memory.reset()
        for x, y in _device_batches(loader, device, max_classes=memory.num_classes):
            h_shared = model.embed(x)
            memory.update(h_shared, y, check_bounds=False)
    finally:
        model.train(was_training)


def _local_label_set(
    loader: DataLoader, local_class_ids: Optional[Sequence[int]]
) -> set:
    """Labels present in the client's training data (reuses `local_class_ids` if given)."""
    if local_class_ids is not None:
        return {int(c) for c in local_class_ids}
    labels: set = set()
    for batch in loader:
        labels.update(int(c) for c in batch[1].unique().tolist())
    return labels


@torch.no_grad()
def compute_old_prototype_drift(
    model: FCLModel,
    start_model: FCLModel,
    loader: DataLoader,
    device: torch.device,
    known_consolidated: set,
    sigma_factor: float = 1.0,
) -> Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Semantic-drift compensation of the OLD prototypes (SDC, Yu et al. 2020), from the
    client's own data and without any old sample.

    `start_model` is the model as received at the start of the round, `model` the trained
    one. Both embed the same local batches (shared embedding, the space of the prototypes).
    For every old class k (known, absent from the local labels, prototype exists):
        w_ik  = exp(-||f_start(x_i) - p_k||^2 / (2 sigma_k^2))
        delta = sum_i w_ik (f_trained(x_i) - f_start(x_i))        (K, d)
        mass  = sum_i w_ik                                          (K,)
    so delta / mass is the drift of the local samples that sit near p_k, which is where the
    old samples of class k probably moved too. sigma_k^2 = sigma_factor^2 * mean_i of the
    squared distance of the local samples to p_k (adaptive bandwidth). The sums, not the
    ratio, are returned: the server adds them across clients (a weighted mean) and uses
    `mass` as the evidence of its EMA (PrototypeAggregator.aggregate_drift).
    Returns None when there is no old class or no data.
    """
    protos = model.classifier.prototypes
    num_classes = protos.shape[0]
    if num_classes == 0:
        return None
    was_training = model.training
    model.eval()
    start_model.eval()
    try:
        h0, h1, ys = [], [], []
        for x, y in _device_batches(loader, device, max_classes=num_classes):
            h0.append(start_model.embed(x))
            h1.append(model.embed(x))
            ys.append(y)
    finally:
        model.train(was_training)
    if not ys:
        return None
    h0, h1, y_all = torch.cat(h0), torch.cat(h1), torch.cat(ys)
    present = {int(c) for c in y_all.unique().tolist()}
    old = [
        c
        for c in sorted(known_consolidated)
        if c not in present and c < num_classes and float(protos[c].norm()) > 0
    ]
    if not old:
        return None
    ref = protos[old].to(h0.device)  # (K, d) in the space of the start model
    d2 = torch.cdist(h0, ref) ** 2  # (N, K)
    sigma2 = (sigma_factor**2) * d2.mean(dim=0, keepdim=True).clamp_min(1e-12)
    w = torch.exp(-d2 / (2.0 * sigma2))  # (N, K)
    sum_delta = w.t() @ (h1 - h0)  # (K, d)
    mass = w.sum(dim=0)  # (K,)
    return torch.tensor(old, dtype=torch.long), sum_delta.cpu(), mass.cpu()


def _kd_term(
    model: FCLModel,
    h: torch.Tensor,
    h_teacher: torch.Tensor,
    known_sorted: list,
    kd_mode: str,
    kd_temperature: float,
    kd_scale_mode: str = "const",
    kd_logit_scale: float = 1.0,
    prd_reduction: str = "sum",
    prd_weight: float = 1.0,
) -> Optional[torch.Tensor]:
    """One KD term on the SHARED embedding. kd_mode: "embedding_mse" | "kl" (per-sample
    distribution over the old prototypes) | "prd" (per-prototype distribution over the batch)
    | "kl+prd" (sum). For the similarity-based modes kd_scale_mode sets the logit scale of
    teacher and student: "const" (kd_logit_scale for both), "local" (the classifier's learned
    scale, detached) or "hybrid" (teacher const, student local). `prd_reduction` ("sum" |
    "mean" over the old prototypes) and `prd_weight` act on the PRD term only. The old
    prototypes are server constants, so student and teacher reuse them."""
    if kd_mode == "embedding_mse":
        return distillation_loss(h, h_teacher)
    if kd_scale_mode == "const":
        s_student = s_teacher = kd_logit_scale
    elif kd_scale_mode == "local":
        s_student = s_teacher = model.classifier.scale.detach()
    elif kd_scale_mode == "hybrid":
        s_student, s_teacher = model.classifier.scale.detach(), kd_logit_scale
    else:
        raise ValueError(f"Unknown kd_scale_mode '{kd_scale_mode}'.")
    terms = []
    if kd_mode in ("kl", "kl+prd"):
        reference = (
            model.classifier.prototypes[known_sorted]
            if len(known_sorted) >= 2
            else None
        )
        terms.append(
            distillation_loss_kl(
                h,
                h_teacher,
                reference,
                temperature=kd_temperature,
                scale_student=s_student,
                scale_teacher=s_teacher,
            )
        )
    if kd_mode in ("prd", "kl+prd"):
        reference = (
            model.classifier.prototypes[known_sorted]
            if len(known_sorted) >= 1
            else None
        )
        prd_term = relation_distillation_loss(
            h,
            h_teacher,
            reference,
            None,
            temperature=kd_temperature,
            scale_student=s_student,
            scale_teacher=s_teacher,
            reduction=prd_reduction,
        )
        if prd_term is not None:
            terms.append(prd_term * prd_weight)
    terms = [t for t in terms if t is not None]
    return sum(terms) if terms else None


def _build_optimizer(
    model: FCLModel, lr: float, lr_scales: Optional[Mapping[str, float]] = None
) -> torch.optim.Optimizer:
    """One Adam over every trainable parameter, in three groups with their own lr scale:

    extractor       feature_extractor (shared, FedAvg'd)
    adapter_global  adapter_global    (shared, FedAvg'd)
    local           the NEWEST local extractor + classifier.scale (never leave the client)

    Frozen local extractors and incorporated blocks have requires_grad=False and are left out.
    Every parameter must belong to a group (or be frozen on purpose); a module added to
    FCLModel without being registered here raises instead of silently not training."""
    scales = {k: 1.0 for k in _LR_SCALE_KEYS}
    for key, value in (lr_scales or {}).items():
        if key not in scales:
            raise ValueError(
                f"Unknown lr scale '{key}'. Expected one of {_LR_SCALE_KEYS}."
            )
        if float(value) <= 0.0:
            raise ValueError(f"lr scale '{key}' must be > 0 (got {value}).")
        scales[key] = float(value)
    extractor = list(model.feature_extractor.parameters())
    adapter = list(model.adapter_global.parameters())
    local = [model.classifier.scale] + [
        p for p in model.der_branch.parameters() if p.requires_grad
    ]
    frozen = list(model.global_der.parameters()) + [
        p for p in model.der_branch.parameters() if not p.requires_grad
    ]
    covered = {id(p) for p in extractor + adapter + local + frozen}
    missing = [n for n, p in model.named_parameters() if id(p) not in covered]
    if missing:
        raise RuntimeError(
            f"Parameters not assigned to any optimizer group: {missing}. Update "
            "_build_optimizer when adding modules to FCLModel."
        )
    groups = (
        (extractor, lr * scales["extractor"]),
        (adapter, lr * scales["adapter_global"]),
        (local, lr * scales["local"]),
    )
    return torch.optim.Adam([{"params": p, "lr": r} for p, r in groups if p])


@torch.no_grad()
def refresh_local_prototypes(
    model: FCLModel, batches: list, class_ids: Sequence[int]
) -> list[int]:
    """Recompute, for `class_ids`, the prototypes of EVERY local block with the current
    extractors (eval mode) and mark the blocks as owned. Frozen blocks give the same values
    every time, the newest one follows the module while it trains. Prototypes of classes that
    are not refreshed are never touched: those of older modules stay exact. Returns the class
    ids that had data."""
    clf = model.classifier
    n_blocks = model.der_branch.num_modules
    if n_blocks == 0 or not class_ids:
        return []
    was_training = model.training
    model.eval()
    try:
        device = clf.prototypes.device
        sums = [torch.zeros(clf.num_classes, d, device=device) for d in clf.local_dims]
        counts = torch.zeros(clf.num_classes, device=device)
        for x, y in batches:
            _, zs = model.embed_der(x)
            for j in range(n_blocks):
                sums[j].index_add_(0, y, zs[j].to(sums[j].dtype))
            counts.index_add_(0, y, torch.ones(len(y), device=device))
    finally:
        model.train(was_training)
    ids = [c for c in class_ids if c < clf.num_classes and counts[c] > 0]
    if not ids:
        return []
    idx = torch.tensor(ids, dtype=torch.long, device=device)
    for j in range(n_blocks):
        clf.set_local_prototypes(j, idx, sums[j][idx] / counts[idx].unsqueeze(1))
    if clf.score_mode == "typ":
        _refresh_cosine_stats(model, batches, idx, n_blocks)
    return ids


@torch.no_grad()
def _refresh_cosine_stats(
    model: FCLModel, batches: list, idx: torch.Tensor, n_blocks: int
):
    """(mean, std) of the cosine of each class's own samples with its prototype, per block
    (the shared block included when the class has a server prototype)."""
    clf = model.classifier
    was_training = model.training
    model.eval()
    try:
        C = clf.num_classes
        dev = clf.prototypes.device
        s1 = [torch.zeros(C, device=dev) for _ in range(n_blocks + 1)]
        s2 = [torch.zeros(C, device=dev) for _ in range(n_blocks + 1)]
        cnt = torch.zeros(C, device=dev)
        for x, y in batches:
            h, zs = model.embed_der(x)
            feats = [h] + list(zs[:n_blocks])
            protos = [clf.prototypes] + [
                clf.local_prototypes(j) for j in range(n_blocks)
            ]
            for b, (f, p) in enumerate(zip(feats, protos)):
                cos = (F.normalize(f, dim=1) * F.normalize(p[y], dim=1)).sum(1)
                s1[b].index_add_(0, y, cos)
                s2[b].index_add_(0, y, cos * cos)
            cnt.index_add_(0, y, torch.ones(len(y), device=dev))
    finally:
        model.train(was_training)
    c = cnt[idx].clamp_min(1)
    for b in range(n_blocks + 1):
        mean = s1[b][idx] / c
        std = (s2[b][idx] / c - mean**2).clamp_min(0).sqrt()
        stats = torch.stack([mean, std], dim=1)
        if b == 0:
            has_proto = clf.prototypes[idx].norm(dim=1) > 0
            if bool(has_proto.any()):
                clf.set_stats(-1, idx[has_proto], stats[has_proto])
        else:
            clf.set_stats(b - 1, idx, stats)


@torch.no_grad()
def collect_global_block_stats(
    model: FCLModel, batches: list, class_ids: Sequence[int]
) -> dict:
    """Per incorporated block g: (class sums, counts, ids) over the local data, to be
    averaged by the server into the block's global prototypes. The blocks are frozen, so
    these statistics are stationary and only second-order-free sums leave the client."""
    if not model.global_der_dims or not class_ids:
        return {}
    was = model.training
    model.eval()
    try:
        C = model.classifier.num_classes
        dev = model.classifier.prototypes.device
        sums = [torch.zeros(C, d, device=dev) for d in model.global_der_dims]
        counts = torch.zeros(C, device=dev)
        for x, y in batches:
            for g, z in enumerate(model.global_blocks(x)):
                sums[g].index_add_(0, y, z.to(sums[g].dtype))
            counts.index_add_(0, y, torch.ones(len(y), device=dev))
    finally:
        model.train(was)
    ids = [c for c in class_ids if c < C and counts[c] > 0]
    if not ids:
        return {}
    idx = torch.tensor(ids, dtype=torch.long, device=dev)
    return {
        g: (sums[g][idx].cpu(), counts[idx].cpu(), idx.cpu())
        for g in range(len(model.global_der_dims))
    }


@torch.no_grad()
def der_block_quality(
    model: FCLModel, batches: list, class_ids: Sequence[int]
) -> float:
    """Nearest-prototype accuracy of the NEWEST local block alone on the local training data
    of `class_ids` (how well the block separates the classes it was trained on). Used by the
    server to pick among simultaneous proposals; not a generalisation estimate."""
    clf = model.classifier
    j = len(clf.local_dims) - 1
    ids = [c for c in class_ids if c < clf.num_classes and bool(clf.owned[c, j])]
    if j < 0 or len(ids) < 2:
        return 0.0
    was = model.training
    model.eval()
    try:
        protos = F.normalize(clf.local_prototypes(j)[ids], dim=1)
        lut = {c: i for i, c in enumerate(ids)}
        hit = n = 0
        for x, y in batches:
            keep = torch.tensor([int(c) in lut for c in y.tolist()], device=y.device)
            if not bool(keep.any()):
                continue
            _, zs = model.embed_der(x[keep])
            pred = (F.normalize(zs[j], dim=1) @ protos.t()).argmax(1)
            tgt = torch.tensor([lut[int(c)] for c in y[keep].tolist()], device=y.device)
            hit += int((pred == tgt).sum())
            n += int(keep.sum())
    finally:
        model.train(was)
    return hit / max(n, 1)


def vote_on_der_block(
    model: FCLModel,
    candidate: dict,
    train_batches: list,
    valloader,
    device: torch.device,
    vote_margin: float,
) -> tuple[float, float, float]:
    """Vote on a candidate DER block: validation accuracy WITHOUT vs WITH the candidate
    attached as an extra global block. Nothing is trained and nothing is kept: the block is
    detached afterwards, so the two arms differ only by the candidate. The voter computes the
    candidate's prototypes for the classes it holds data of (its own training split); the
    other classes do not own the block and score without it, as everywhere else.
    Returns (vote, acc_before, acc_after)."""
    from torch import nn

    _, acc_before = test_fn(model, valloader, device)
    width = int(candidate["width"])
    module = model.der_branch.factory(width).to(device)
    module.load_state_dict(candidate["state"])
    module.eval()
    for p_ in module.parameters():
        p_.requires_grad_(False)

    clf = model.classifier
    sums = torch.zeros(clf.num_classes, width, device=device)
    counts = torch.zeros(clf.num_classes, device=device)
    with torch.no_grad():
        for x, y in train_batches:
            z = module(x)
            sums.index_add_(0, y, z)
            counts.index_add_(0, y, torch.ones(len(y), device=device))
    ids = (counts > 0).nonzero().flatten()
    g = clf.add_global_block(width)
    clf.set_global_block_prototypes(g, sums[ids] / counts[ids].unsqueeze(1), ids)
    model.global_der = nn.ModuleList(list(model.global_der) + [module])
    model.global_der_dims = list(model.global_der_dims) + [width]
    try:
        _, acc_after = test_fn(model, valloader, device)
    finally:
        clf.drop_last_global_block()
        model.global_der = nn.ModuleList(list(model.global_der)[:-1])
        model.global_der_dims = list(model.global_der_dims)[:-1]
    vote = float(acc_after - acc_before > vote_margin)
    return vote, float(acc_before), float(acc_after)


def der_refresh_ids(model: FCLModel, local_labels: set) -> list[int]:
    """Local classes whose local prototypes must be (re)computed this round: those that no
    local block owns yet, and those owned by the NEWEST block (still trainable)."""
    clf = model.classifier
    if len(clf.local_dims) == 0:
        return sorted(local_labels)
    last = len(clf.local_dims) - 1
    out = []
    for c in sorted(local_labels):
        if c >= clf.num_classes:
            continue
        row = clf.owned[c]
        if (not bool(row.any())) or bool(row[last]):
            out.append(c)
    return out


def _der_train_step(
    model: FCLModel,
    x: torch.Tensor,
    y: torch.Tensor,
    memory: PrototypeMemory,
    optimizer: torch.optim.Optimizer,
    *,
    ce_index,
    known_consolidated: set,
    known_sorted: list,
    lambda_proto: float,
    lambda_kd: float,
    embed_global: Optional[Callable],
    kd_mode: str,
    kd_temperature: float,
    kd_scale_mode: str,
    kd_logit_scale: float,
    prd_reduction: str,
    prd_weight: float,
    proximal_mu: float,
    prox_params: list,
    prox_ref: list,
    own_ids: Sequence[int],
    old_ids: Sequence[int],
    aux_head: Optional[torch.nn.Module],
    lambda_aux: float,
    lambda_margin: float,
    margin: float,
    lambda_shared_ce: float = 0.0,
) -> Optional[torch.Tensor]:
    """One step of the DER-like local branch.

        L = CE(scores over all classes)           final scores = mean over OWNED blocks
          + lambda_proto  * L_proto(h_shared)     shared embedding vs the server prototypes
          + lambda_aux    * L_aux(z_newest)       newest block separates this step's classes
          + lambda_margin * L_margin(scores)      true class beats the hardest OLD class
          + lambda_kd     * KD(h_shared, teacher) shared branch stays close to the round start
          [+ mu/2 ||w - w_round_start||^2]

    Trainable: shared extractor + adapter_global (FedAvg'd), the NEWEST local extractor and
    the classifier scale. Frozen local extractors cannot change.
    """
    h_shared, g_blocks, z_blocks = model.embed_blocks(x)
    memory.update(
        h_shared, y, check_bounds=False
    )  # the server only sees the shared block
    if model.classifier.num_classes == 0:
        return None
    optimizer.zero_grad()
    logits = model.classifier(h_shared, z_blocks, g_blocks)
    loss = _class_ce(logits, y, ce_index)
    if lambda_shared_ce > 0.0 and len(z_blocks) > 0:
        # The shared branch must also work ALONE (it is what the server evaluates and what
        # classes absent from this client rely on). When the shared block is down-weighted or
        # left out of the combined score it would receive no classification gradient, so it
        # gets its own cross-entropy over the shared-only scores.
        loss = loss + lambda_shared_ce * _class_ce(
            model.classifier(h_shared, None, g_blocks), y, ce_index
        )
    lp = prototype_alignment_loss(
        h_shared, y, model.classifier.prototypes, known_consolidated
    )
    if lp is not None:
        loss = loss + lambda_proto * lp
    if lambda_aux > 0.0 and aux_head is not None and len(own_ids) > 1:
        loss = loss + lambda_aux * block_aux_loss(z_blocks[-1], y, aux_head, own_ids)
    if lambda_margin > 0.0 and len(old_ids) > 0:
        loss = loss + lambda_margin * old_margin_loss(logits, y, old_ids, margin)
    if embed_global is not None and lambda_kd > 0.0:
        kd = _kd_term(
            model,
            h_shared,
            embed_global(x),
            known_sorted,
            kd_mode,
            kd_temperature,
            kd_scale_mode,
            kd_logit_scale,
            prd_reduction,
            prd_weight,
        )
        if kd is not None:
            loss = loss + lambda_kd * kd
    if proximal_mu > 0.0:
        loss = loss + 0.5 * proximal_mu * sum(
            (p - r).pow(2).sum() for p, r in zip(prox_params, prox_ref)
        )
    loss.backward()
    optimizer.step()
    return loss.detach()


def train_fn(
    model: FCLModel,
    trainloader: DataLoader,
    memory: PrototypeMemory,
    epochs: int,
    lr: float,
    device: torch.device,
    known_consolidated: Optional[set] = None,
    lambda_proto: float = 1.0,
    lambda_kd: float = 0.0,
    kd_mode: str = "kl",
    kd_temperature: float = 2.0,
    frozen_embed_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    proximal_mu: float = 0.0,
    local_class_ids: Optional[Sequence[int]] = None,
    proto_prepass: bool = False,
    lr_scales: Optional[Mapping[str, float]] = None,
    kd_scale_mode: str = "const",
    kd_logit_scale: float = 1.0,
    prd_reduction: str = "sum",
    prd_weight: float = 1.0,
    der_cfg: Optional[Mapping] = None,
) -> float:
    """Local training of one round. Returns the mean loss.

    `known_consolidated`   classes the server already has a prototype for.
    `frozen_embed_fn`      KD teacher (shared embedding); None -> snapshot of the model now.
    `local_class_ids`      when given, the CE only sees these classes (flag ce-local-classes).
    `proto_prepass`        write provisional prototypes for classes the server has not seen.
    `der_cfg`              lambda_aux, lambda_margin, margin, lambda_kd (override),
                           lambda_shared_ce (CE of the shared branch alone, default 1.0).
    With local extractors present, the prototypes of the classes the newest block owns are
    refreshed at the start of every epoch (they move with the block) and once more at the
    end; prototypes owned by frozen blocks are never touched."""
    if kd_mode not in VALID_KD_MODES:
        raise ValueError(
            f"Invalid kd_mode: {kd_mode}. Must be one of {VALID_KD_MODES}."
        )
    if prd_reduction not in ("sum", "mean"):
        raise ValueError(
            f"Invalid prd_reduction: {prd_reduction}. Must be 'sum' or 'mean'."
        )
    cfg = dict(der_cfg or {})
    lambda_kd = float(cfg.get("lambda_kd", lambda_kd))

    model.to(device)
    model.train()
    known_consolidated = known_consolidated or set()
    known_sorted = sorted(known_consolidated)
    embed_global = None
    if lambda_kd > 0.0:
        embed_global = (
            frozen_embed_fn
            if frozen_embed_fn is not None
            else model.frozen_global_embed_fn()
        )
    prox_params, prox_ref = [], []
    if proximal_mu > 0.0:
        prox_params = model.global_branch_parameters()
        prox_ref = [p.detach().clone() for p in prox_params]

    optimizer = _build_optimizer(model, lr, lr_scales)
    memory.expand(model.classifier.num_classes)
    ce_index = _build_ce_index(local_class_ids, model.classifier.num_classes, device)
    if proto_prepass:
        provisional_prototypes(model, trainloader, device, known_consolidated)

    local_labels = _local_label_set(trainloader, local_class_ids)
    has_local = model.der_branch.num_modules > 0
    refresh_ids = der_refresh_ids(model, local_labels) if has_local else []
    own_ids = sorted(refresh_ids)
    old_ids = [
        c
        for c in known_sorted
        if c not in local_labels
        and c < model.classifier.num_classes
        and float(model.classifier.prototypes[c].norm()) > 0
    ]
    aux_head = None
    if has_local and float(cfg.get("lambda_aux", 0.0)) > 0.0 and len(own_ids) > 1:
        aux_head = torch.nn.Linear(model.der_branch.block_dims[-1], len(own_ids)).to(
            device
        )
        optimizer.add_param_group({"params": list(aux_head.parameters()), "lr": lr})
    batches = _device_batches(trainloader, device, max_classes=memory.num_classes)

    running_loss, n_batches = (
        0.0,
        0,
    )  # running_loss becomes a device tensor (no per-step sync)
    for _ in range(epochs):
        if has_local:
            refresh_local_prototypes(model, batches, refresh_ids)
        model.train()
        for x, y in batches:
            step_loss = _der_train_step(
                model,
                x,
                y,
                memory,
                optimizer,
                ce_index=ce_index,
                known_consolidated=known_consolidated,
                known_sorted=known_sorted,
                lambda_proto=lambda_proto,
                lambda_kd=lambda_kd,
                embed_global=embed_global,
                kd_mode=kd_mode,
                kd_temperature=kd_temperature,
                kd_scale_mode=kd_scale_mode,
                kd_logit_scale=kd_logit_scale,
                prd_reduction=prd_reduction,
                prd_weight=prd_weight,
                proximal_mu=proximal_mu,
                prox_params=prox_params,
                prox_ref=prox_ref,
                own_ids=own_ids,
                old_ids=old_ids,
                aux_head=aux_head,
                lambda_aux=float(cfg.get("lambda_aux", 0.0)),
                lambda_margin=float(cfg.get("lambda_margin", 0.0)),
                margin=float(cfg.get("margin", 4.0)),
                lambda_shared_ce=float(cfg.get("lambda_shared_ce", 1.0)),
            )
            if step_loss is not None:
                running_loss = running_loss + step_loss
                n_batches += 1
    if has_local:
        refresh_local_prototypes(model, batches, refresh_ids)
    return float(running_loss) / max(n_batches, 1)


def test_fn(
    model: FCLModel,
    valloader: DataLoader,
    device: torch.device,
    branch: str = "local",
):
    """Accuracy/loss on a client loader.
    branch="local": everything the client has (shared embedding, incorporated blocks and its
    own extractors). branch="global": what every client shares (shared embedding and
    incorporated blocks); the difference between the two is the personalisation gain."""
    if branch not in ("local", "global"):
        raise ValueError(f"Invalid branch '{branch}'. Must be 'local' or 'global'.")
    model.to(device)
    model.eval()
    correct, total, loss_sum, n_batches = 0, 0, 0.0, 0
    with torch.no_grad():
        for x, y in valloader:
            x, y = x.to(device), y.to(device)
            if model.classifier.num_classes == 0:
                continue
            logits = model.predict_logits(x, branch)
            loss_sum += F.cross_entropy(logits, y).detach()
            correct += (logits.argmax(dim=1) == y).sum()
            total += y.size(0)
            n_batches += 1
    if total == 0:
        return 0.0, 0.0
    return float(loss_sum) / max(n_batches, 1), float(correct) / total


def compute_interference(
    model: FCLModel,
    loader: DataLoader,
    known_consolidated: set,
    device: torch.device,
) -> Optional[float]:
    """Crowding of the classes present in the local data against the old global prototypes.

    For every local class c: p_c is its local prototype (mean of the normalised shared
    embeddings, what the pre-pass builds) while the server has no prototype for it yet, and
    the global prototype afterwards. "Old" classes are the known ones that are NOT in the
    local data. Returns the mean over local classes of max_old cos(p_c, p_old): close to 1
    when the classes being learned sit where old classes already are (the situation in
    which learning them conflicts with keeping the old geometry). None when there is no
    local data or no old class with a prototype (e.g. the first step).

    This is a diagnostic/trigger pass: it iterates the (shuffling) training loader, which
    would advance the global RNG and change the batch order of the training that follows.
    The RNG state is therefore saved and restored, so switching the diagnostics on does not
    change the training trajectory.
    """
    model.eval()
    devices = [device] if device.type == "cuda" else []
    with torch.no_grad(), torch.random.fork_rng(devices=devices):
        sums: dict = {}
        counts: dict = {}
        for x, y in _device_batches(loader, device):
            h_shared = model.embed(x)
            h_shared = F.normalize(h_shared, dim=1)
            for c in y.unique().tolist():
                m = y == c
                sums[c] = sums.get(c, 0) + h_shared[m].sum(0)
                counts[c] = counts.get(c, 0) + int(m.sum())
        if not sums:
            return None
        protos = model.classifier.prototypes

        def _has_proto(c: int) -> bool:
            return c < protos.shape[0] and float(protos[c].norm()) > 0.0

        local = {
            c: (
                F.normalize(protos[c], dim=0)
                if (c in known_consolidated and _has_proto(c))
                else F.normalize(sums[c] / counts[c], dim=0)
            )
            for c in sums
        }
        old = [c for c in known_consolidated if c not in sums and _has_proto(c)]
        if not old:
            return None
        p_old = F.normalize(protos[old], dim=1)
        values = [float((p_old @ p).max()) for p in local.values()]
        return sum(values) / len(values)
