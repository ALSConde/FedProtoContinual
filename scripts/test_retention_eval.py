"""Data-level checks of the retention evaluation:
python scripts/test_retention_eval.py

The evaluation set of a client at round r holds its held-out recordings of EVERY class seen
up to r. It is only valid if (1) none of those windows was ever a training window, in any
round, and (2) the validation windows of a class do not change from round to round.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.utils.data.utd_mahd_dataset import (
    classes_seen_until_round,
    load_data,
    load_seen_eval_loader,
    schedule_from_config,
)

DATA = ROOT / "storage" / "utd_mhad"
RPS, CPS, TOTAL = 2, 3, 12
BASE = dict(
    num_partitions=5,
    root=str(DATA),
    window_size=60,
    stride=30,
    dirichlet_alpha=0.5,
    batch_size=32,
    classes_per_step=CPS,
    rounds_per_step=RPS,
    num_classes_total=TOTAL,
    dirichlet_mode="static",
    held_out_subjects=[6, 7, 8],
    partition_mode="subject",
    val_split="recording",
    class_retention="none",
    seed=0,
)


def idx(loader):
    return set(loader.dataset.indices.tolist()) if len(loader.dataset) else set()


def run(order: str, partition_id: int) -> None:
    sched = schedule_from_config(
        {"class-order": order, "class-order-seed": 3}, TOTAL, CPS
    )
    order_list = [c for step in sched for c in step]
    kw = dict(BASE, partition_id=partition_id, class_order=order_list)
    rounds = range(1, RPS * len(sched) + 1)

    train_all, val_step, seen_val = set(), {}, {}
    for r in rounds:
        tr, va, _ = load_data(current_round=r, **kw)
        train_all |= idx(tr)
        val_step[r] = idx(va)
        loader, present = load_seen_eval_loader(current_round=r, **kw)
        seen_val[r] = idx(loader)
        labels = (
            np.asarray(loader.dataset.dataset.labels)[list(seen_val[r])]
            if seen_val[r]
            else []
        )
        seen = set(classes_seen_until_round(r, RPS, sched))
        assert (
            set(int(c) for c in labels) <= seen
        ), "evaluated a class that was not seen yet"
        assert set(present) <= seen

    # (1) never a training window, in any round
    for r in rounds:
        assert not (
            seen_val[r] & train_all
        ), f"round {r}: retention-eval windows were trained on"
    # (2) what is validation at the step of a class stays validation, and the set only grows
    for r in rounds:
        for earlier in range(1, r + 1):
            assert (
                val_step[earlier] <= seen_val[r]
            ), f"val of round {earlier} missing at round {r}"
    for r in list(rounds)[1:]:
        assert seen_val[r - 1] <= seen_val[r], "retention-eval set shrank"
    # (3) it really contains old classes later on
    last = max(rounds)
    labels_last = np.asarray(
        load_seen_eval_loader(current_round=last, **kw)[0].dataset.dataset.labels
    )
    n_old = sum(1 for i in seen_val[last] if int(labels_last[i]) not in set(sched[-1]))
    assert n_old > 0, "no old-class window in the final retention evaluation"
    print(
        f"ok  order={order:10s} client={partition_id}: {len(seen_val[last])} eval windows "
        f"({n_old} of old classes), 0 overlap with the {len(train_all)} training windows"
    )


def test_guards() -> None:
    kw = dict(BASE, partition_id=0, current_round=3)
    for bad, msg in (
        (dict(val_split="window"), "val-split"),
        (dict(class_retention="dirichlet"), "class-retention"),
        (dict(dirichlet_mode="dynamic"), "dirichlet-mode"),
    ):
        try:
            load_seen_eval_loader(**{**kw, **bad})
        except ValueError as e:
            assert msg in str(e), e
        else:
            raise AssertionError(f"expected ValueError for {bad}")
    print("ok  guards (window split / Dirichlet thinning / dynamic mode are refused)")


if __name__ == "__main__":
    if not DATA.exists():
        sys.exit(f"{DATA} not found: skipped")
    for order in ("sequential", "random"):
        for pid in (0, 3):
            run(order, pid)
    test_guards()
