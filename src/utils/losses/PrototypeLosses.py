"""Relational distillation of the shared embedding (PRD, Asadi et al., ICML 2023, Eq. 5-6).

For every old prototype, the softmax OVER THE BATCH of its similarities to the samples must not
change with respect to the teacher (KL student||teacher, as written in the paper): it keeps
old prototypes meaningful while the representation moves, using the new-class data as a proxy
(no replay). Prototypes are server constants; only the embeddings receive gradient.
"""

from typing import Optional, Union
import torch
import torch.nn.functional as F


def relation_distillation_loss(
    h_student: torch.Tensor,
    h_teacher: torch.Tensor,
    prototypes_student: Optional[torch.Tensor],
    prototypes_teacher: Optional[torch.Tensor] = None,
    temperature: float = 2.0,
    scale_student: Union[float, torch.Tensor] = 1.0,
    scale_teacher: Optional[Union[float, torch.Tensor]] = None,
    reduction: str = "sum",
) -> Optional[torch.Tensor]:
    """Prototype-sample relation distillation (PRD, Eq. 5-6).

    Two prototype sets, as in the paper's notation, row k of both referring to the SAME class:
      prototypes_student   P^t_k      current prototypes, paired with the current model f_t;
      prototypes_teacher   P^{t-1}_k  prototypes frozen at the end of the previous task,
                                      paired with the previous model f_{t-1}.
    For each old class k the similarities to the B samples of the batch are turned into a
    distribution OVER THE BATCH,
        P_t(k)_i     = softmax_i( s * cos(P^t_k,     f_t(x_i))     / T )
        P_{t-1}(k)_i = softmax_i( s * cos(P^{t-1}_k, f_{t-1}(x_i)) / T )
    and the student's must match the teacher's. Contrast with `distillation_loss_kl`, which
    builds a distribution over PROTOTYPES for each sample: PRD preserves the relative
    ordering of the samples around every old prototype, so old prototypes stay in a
    consistent place of the moving embedding space.

    `prototypes_teacher=None` reuses the student's prototypes (detached) for the teacher: the
    case where the prototypes did not move between t-1 and t, e.g. the FPC client, whose
    prototypes are constants received from the server. In the paper the old prototypes are
    learned parameters that this very loss updates (it is how they follow the representation),
    so there P^t_k != P^{t-1}_k after the first step; here that happens whenever
    `prototypes_student` carries gradient (requires_grad), which flows back to it. The teacher
    side never receives gradient.

    Direction: KL(student || teacher) = sum_i q_s(i) [log q_s(i) - log q_t(i)], exactly as in
    the paper (Eq. 6, KL(P_t(k) || P_{t-1}(k)) with t the current model and t-1 the
    previous one). Note this is the reverse of the usual distillation direction
    KL(teacher || student): it is mode-seeking, so the student is penalised mostly where it
    puts mass on samples the teacher considers far from the prototype. Scaled by T^2 like the
    other KD term (the paper has no T^2).

    reduction over the K prototypes:
      "sum"   as in Eq. 6 of the paper. The magnitude, and above all the GRADIENT, grows
              linearly with K: with the near-collinear prototypes of the loss screen the PRD
              gradient went from ~0.8x to ~7.6x the CE gradient between K=3 and K=27
              (scripts/prd_magnitude_probe.py), so the weight must be retuned as K grows.
      "mean"  divided by K: a weight that does not depend on how many classes are known.
    """
    if reduction not in ("sum", "mean"):
        raise ValueError(f"reduction must be 'sum' or 'mean', got '{reduction}'.")
    if prototypes_student is None or prototypes_student.shape[0] < 1:
        return None
    if h_student.size(0) < 2:
        return None  # a softmax over one sample carries no relation
    if prototypes_teacher is None:
        prototypes_teacher = prototypes_student.detach()
    elif prototypes_teacher.shape != prototypes_student.shape:
        raise ValueError(
            "prototypes_student and prototypes_teacher must hold the same classes in the "
            f"same order, got {tuple(prototypes_student.shape)} vs "
            f"{tuple(prototypes_teacher.shape)}."
        )
    else:
        prototypes_teacher = prototypes_teacher.detach()
    if scale_teacher is None:
        scale_teacher = scale_student
    p_s = F.normalize(prototypes_student, dim=1)  # P^t_k
    p_t = F.normalize(prototypes_teacher, dim=1)  # P^{t-1}_k
    sim_s = (F.normalize(h_student, dim=1) @ p_s.t()) * (scale_student / temperature)
    sim_t = (F.normalize(h_teacher, dim=1) @ p_t.t()) * (scale_teacher / temperature)
    log_q_s = F.log_softmax(sim_s, dim=0)  # normalise over the batch, per prototype
    log_q_t = F.log_softmax(sim_t, dim=0)
    # KL(student || teacher): F.kl_div(input, target) = target * (log target - input)
    kl_per_proto = F.kl_div(log_q_t, log_q_s, reduction="none", log_target=True).sum(
        dim=0
    )
    reduced = kl_per_proto.sum() if reduction == "sum" else kl_per_proto.mean()
    return reduced * (temperature**2)
