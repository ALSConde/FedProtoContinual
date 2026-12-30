"""Minimal federated Class-IL simulator for the refactor (no Flower runtime, no Ray).

It drives the REAL client handlers (`src.client.Client_app.train`) with hand-built Flower
Message / Context objects and a ~40-line server (weighted FedAvg of the shared arrays +
`PrototypeAggregator`), then evaluates every client's model on the held-out subjects of
UTD-MHAD, per class step, so that retention of old classes can be read directly.

    python scripts/sim_der_fcl.py --arm der --steps 4 --rounds-per-step 3 --seeds 0
    python scripts/sim_der_fcl.py --arm all  --seeds 0 1

Arms (all share data, seed, KD teacher, prototypes aggregation, optimizer):
    shared         no local branch at all (shared embedding only)      [lower reference]
    der            DER-like local branch (cross-entropy objective)
    der_w25        der with the shared block at weight 0.25 in the score
    der_w0_aux     der + auxiliary loss on the newest block
    der_w0_margin  der + margin against the hardest old class
    der_typ        der with the typicality score
    der_inc        der + incorporation of the newest local extractor
    der_inc_aux    der_inc + auxiliary loss

Reported per step t (mean over clients; every client is tested on ALL seen classes, so a
client is also tested on classes it never saw, exactly as in Class-IL):
    acc      accuracy over all seen classes          acc_old  over classes of earlier steps
    acc_new  over the classes of the current step    shared_acc  same with the shared block only
"""

import argparse
import json
import pickle
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from flwr.app import (
    ArrayRecord,
    ConfigRecord,
    Context,
    Message,
    RecordDict,
)

from flwr.supercore.task_identity import TaskIdentity

TaskIdentity.task_id, TaskIdentity.run_id, TaskIdentity.node_id = 1, 1, 0

import src.client.Client_app as CA
from src.client.ClientTask import test_fn
from src.server.DerIncorporation import DerIncorporationState
from src.server.PrototypeAggregator import PrototypeAggregator
from src.utils.ablation import resolve_ablation_flags
from src.utils.data.utd_mahd_dataset import (
    schedule_from_config,
    load_server_test_set,
)

ARMS = {
    "shared": {"enable-expansion": False},
    "der": {},
    "der_cos": {"der-score": "cos"},
    "der_w25": {"der-shared-weight": 0.25},
    "der_w50": {"der-shared-weight": 0.5},
    "der_w100": {"der-shared-weight": 1.0},
    "der_z": {"der-shared-weight": 1.0, "der-score": "z", "der-score-temp": 3.0},
    "der_z_w0": {"der-shared-weight": 0.0, "der-score": "z", "der-score-temp": 3.0},
    "der_w0_aux": {"der-lambda-aux": 0.5},
    "der_w0_margin": {"der-lambda-margin": 0.5},
    "der_typ": {"der-score": "typ"},
    "der_inc": {"enable-incorporation": True},
    "der_inc_aux": {"enable-incorporation": True, "der-lambda-aux": 0.5},
}


def base_config(args) -> dict:
    with open(ROOT / "pyproject.toml", "rb") as f:
        cfg = tomllib.load(f)["tool"]["flwr"]["app"]["config"]
    if args.mode == "dirichlet":
        # all classes of the client's subject, quantities per class drawn from a Dirichlet
        # (some classes may be absent); no class schedule, the DER branch grows every
        # `der-module-rounds` rounds when classes the local branch does not own appear.
        scenario = {
            "training-scenario": "federated",
            "class-retention": "dirichlet",
            "dirichlet-alpha": args.alpha,
            "dirichlet-mode": "static",
            "num-classes-total": 27,
            "num-server-rounds": args.rounds,
            "der-module-rounds": args.eval_every,
        }
    else:
        scenario = {
            "training-scenario": "class-incremental",
            "classes-per-step": args.classes_per_step,
            "num-classes-total": args.classes_per_step * args.steps,
            "rounds-per-step": args.rounds_per_step,
            "num-server-rounds": args.steps * args.rounds_per_step,
            "class-retention": "none",
            "class-order": args.class_order,
            "class-order-seed": args.class_order_seed,
        }
    cfg.update(scenario)
    cfg.update(
        {
            "data-root": str(ROOT / "storage" / "utd_mhad"),
            "local-epochs": args.local_epochs,
            "batch-size": 32,
            "enable-incorporation": False,
            "der-propose-min-rounds": 2,
            "enable-kd": True,
            "tau": args.tau,
            "der-block-dim": args.block_dim,
            "der-max-modules": args.steps,
        }
    )
    return cfg


def make_context(run_config: dict, pid: int, n: int) -> Context:
    return Context(
        run_id=1,
        node_id=pid,
        node_config={"partition-id": pid, "num-partitions": n},
        state=RecordDict(),
        run_config=run_config,
    )


def fedavg(replies) -> dict:
    total = sum(float(r.content["metrics"]["num-examples"]) for r in replies)
    acc: dict = {}
    for r in replies:
        w = float(r.content["metrics"]["num-examples"]) / max(total, 1.0)
        for k, v in r.content["arrays"].to_torch_state_dict().items():
            acc[k] = acc[k] + w * v.float() if k in acc else w * v.float()
    return acc


@torch.no_grad()
def with_blocks(arrays: dict, inc: DerIncorporationState) -> dict:
    """Arrays with exactly the incorporated blocks the server currently holds."""
    out = {k: v for k, v in arrays.items() if not k.startswith("global_der.")}
    for i, b in enumerate(inc.blocks):
        for k, v in b["state"].items():
            out[f"global_der.{i}.{k}"] = v
    return out


@torch.no_grad()
def evaluate_client(
    ctx: Context,
    arrays: dict,
    protos,
    test_loader,
    seen: list,
    new: list,
    device,
    inc=None,
    present=None,
):
    cfg = ctx.run_config
    model = CA._build_model(ctx)
    model.to(device)
    if inc is not None:
        model.load_global_der_topology(inc.topology)
        arrays = with_blocks(arrays, inc)
    model.set_global_arrays(arrays)
    known = CA._load_local_state(ctx, model, device)
    model.to(device).eval()
    mu, ids = protos
    model.classifier.update_from_global(mu, ids)
    if inc is not None:
        for g_, (mu_g, ids_g) in inc.block_prototypes().items():
            model.classifier.set_global_block_prototypes(g_, mu_g, ids_g)
    out = {}
    seen_t = torch.tensor(sorted(seen), device=device)
    new_t = torch.tensor(new, device=device)
    mask_cls = torch.full((model.classifier.num_classes,), float("-inf"), device=device)
    mask_cls[seen_t] = 0.0
    old_t = torch.tensor([c for c in sorted(seen) if c not in new], device=device)
    mask_old = torch.full_like(mask_cls, float("-inf"))
    if len(old_t):
        mask_old[old_t] = 0.0
    # variant with the shared block switched off: score on local blocks only
    local_clf = None
    if model.der_branch.num_modules > 0:
        import copy

        local_clf = copy.deepcopy(model.classifier)
        local_clf.prototypes.zero_()
    store = {k: ([], []) for k in ("local", "global", "local_only")}
    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        keep = torch.isin(y, seen_t)
        if not bool(keep.any()):
            continue
        x, y = x[keep], y[keep]
        for branch in ("local", "global", "local_only"):
            if branch == "local_only":
                if local_clf is None:
                    continue
                h_s, zs = model.embed_der(x)
                logits = local_clf(h_s, zs)
            else:
                logits = model.predict_logits(x, branch)
            store[branch][0].append(logits)
            store[branch][1].append(y)
    for branch, (lg, ys) in store.items():
        if not lg:
            continue
        lg, y = torch.cat(lg), torch.cat(ys)
        is_new = torch.isin(y, new_t)
        pred = (lg + mask_cls).argmax(1)
        tag = {"local": "", "global": "shared_", "local_only": "lo_"}[branch]
        out[tag + "acc"] = (pred == y).float().mean().item()
        if branch == "local" and present is not None:
            # classes the client holds training data of vs classes only OTHER clients have
            is_pres = torch.isin(y, torch.tensor(sorted(present), device=device))
            for name, m_ in (("acc_present", is_pres), ("acc_absent", ~is_pres)):
                out[name] = (
                    (pred[m_] == y[m_]).float().mean().item()
                    if bool(m_.any())
                    else float("nan")
                )
        if branch != "global":
            out[tag + "acc_new"] = (
                (pred[is_new] == y[is_new]).float().mean().item()
                if bool(is_new.any())
                else float("nan")
            )
            if bool((~is_new).any()):
                out[tag + "acc_old"] = (
                    (pred[~is_new] == y[~is_new]).float().mean().item()
                )
                pred_c = (lg + mask_old).argmax(
                    1
                )  # old classes only: is the old geometry intact?
                out[tag + "old_cond"] = (
                    (pred_c[~is_new] == y[~is_new]).float().mean().item()
                )
            else:
                out[tag + "acc_old"] = out[tag + "old_cond"] = float("nan")
    return out


def client_retention(ctxs, arrays: dict, inc, proto_bytes, rnd: int) -> dict:
    """Client-side retention through the REAL evaluate handler: each client on its own held-out
    recordings of every class seen so far, weighted by sample counts (as the server does).
    """
    conf = ConfigRecord(
        {
            "server_round": rnd,
            **({"global_prototypes": proto_bytes} if proto_bytes else {}),
        }
    )
    ev_arrays = inc.on_configure_train(ArrayRecord(arrays), conf)
    inc._signal = None
    conf["vote_round"] = False
    replies = []
    for pid, ctx in enumerate(ctxs):
        m_ = Message(
            content=RecordDict({"arrays": ev_arrays, "config": conf}),
            dst_node_id=pid,
            message_type="evaluate",
        )
        replies.append(CA.evaluate(m_, ctx).content["metrics"])
    out = {}
    for key, n_key in (
        ("seen", "eval_seen_n"),
        ("old", "eval_old_n"),
        ("new", "eval_new_n"),
    ):
        for suffix, tag in (("", ""), ("_global", "_g")):
            num = sum(
                float(m[f"eval_{key}_acc{suffix}"]) * float(m[n_key]) for m in replies
            )
            den = sum(float(m[n_key]) for m in replies)
            out[f"ret_{key}{tag}"] = num / den if den > 0 else float("nan")
    return out


def run(arm: str, seed: int, args) -> list[dict]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = base_config(args)
    cfg["seed"] = seed
    if args.lr is not None:
        cfg["learning-rate"] = args.lr
    cfg.update(ARMS[arm])
    device = torch.device("cpu")
    n = args.clients
    ctxs = [make_context(cfg, i, n) for i in range(n)]
    flags = resolve_ablation_flags(cfg)
    schedule = (
        schedule_from_config(cfg, cfg["num-classes-total"], cfg["classes-per-step"])
        if args.mode == "class-il"
        else None
    )
    test_loader = load_server_test_set(
        cfg["data-root"],
        [int(s) for s in str(cfg["server-eval-subjects"]).split(",")],
        cfg["window-size"],
        cfg["stride"],
        64,
    )
    inc = DerIncorporationState(
        enabled=flags.enable_incorporation,
        quorum=float(cfg.get("candidacy-quorum", 0.5)),
        max_blocks=int(cfg.get("der-max-global-blocks", 3)),
        monitor_rounds=int(cfg.get("incorporation-monitor-rounds", 3)),
        degrade_tolerance=float(cfg.get("incorporation-degrade-tolerance", 0.05)),
    )
    arrays = CA._build_model(ctxs[0]).get_global_arrays()
    agg = PrototypeAggregator(embedding_dim=cfg["hidden-dim"], tau=float(cfg["tau"]))
    proto_bytes = None
    rows = []
    rounds = cfg["num-server-rounds"]
    t0 = time.time()
    for rnd in range(1, rounds + 1):
        replies = []
        for pid, ctx in enumerate(ctxs):
            conf = {
                "lr": float(cfg["learning-rate"]),
                "server_round": rnd,
                "incorp_status": "false",
                "candidate_outcome_partition_id": -1,
                "incorporation_outcome_status": "none",
                "last_incorporation_reverted": False,
                "last_incorporation_confirmed": False,
                "candidacy_locked": True,
            }
            if proto_bytes is not None:
                conf["global_prototypes"] = proto_bytes
            conf_rec = ConfigRecord(conf)
            if pid == 0:
                send_arrays = inc.on_configure_train(ArrayRecord(arrays), conf_rec)
            else:  # the server configures once per round; reuse the same record content
                conf_rec = ConfigRecord({**conf, **{k: v for k, v in cfg_inc.items()}})
            if pid == 0:
                cfg_inc = {k: conf_rec[k] for k in conf_rec.keys() if k not in conf}
            msg = Message(
                content=RecordDict({"arrays": send_arrays, "config": conf_rec}),
                dst_node_id=pid,
                message_type="train",
            )
            replies.append(CA.train(msg, ctx))
        arrays = fedavg(replies)
        inc.on_aggregate_train(replies)
        stats = []
        for r in replies:
            s = pickle.loads(r.content["config"]["proto_stats"])
            if s[2] is not None and len(s[2]) > 0:
                stats.append(s)
        if stats:
            agg.aggregate(stats)
            mu, ids = agg.get_prototypes_raw()
            proto_bytes = pickle.dumps((mu, ids))
        if inc.enabled:  # evaluate phase: vote on a pending candidate / track accuracy
            conf_e = ConfigRecord(
                {
                    "server_round": rnd,
                    **({"global_prototypes": proto_bytes} if proto_bytes else {}),
                }
            )
            ev_arrays = inc.on_configure_train(ArrayRecord(arrays), ConfigRecord({}))
            inc._signal = None  # the signal belongs to the next train configure
            inc.on_configure_evaluate(ev_arrays, conf_e)
            ev = []
            for pid, ctx in enumerate(ctxs):
                m_ = Message(
                    content=RecordDict({"arrays": ev_arrays, "config": conf_e}),
                    dst_node_id=pid,
                    message_type="evaluate",
                )
                ev.append(CA.evaluate(m_, ctx))
            tot = sum(float(r.content["metrics"]["num-examples"]) for r in ev) or 1.0
            acc_e = (
                sum(
                    float(r.content["metrics"]["eval_acc"])
                    * float(r.content["metrics"]["num-examples"])
                    for r in ev
                )
                / tot
            )
            pending_before = inc.pending is not None
            inc.on_aggregate_evaluate(ev, {"eval_acc": acc_e})
            if pending_before or inc._signal in ("reverted", "confirmed"):
                print(
                    f"[server der-incorporation round {rnd}: signal={inc._signal} blocks={len(inc.blocks)}]"
                )
        period = args.rounds_per_step if args.mode == "class-il" else args.eval_every
        if rnd % period == 0:
            step = rnd // period - 1
            if schedule is not None:
                seen = [c for s in schedule[: step + 1] for c in s]
                new = list(schedule[step])
            else:
                seen, new = list(range(cfg["num-classes-total"])), []
            mu, ids = agg.get_prototypes_raw()
            res = []
            for i in range(n):
                present = None
                if args.mode == "dirichlet":
                    fake = type(
                        "M", (), {"content": {"config": {"server_round": rnd}}}
                    )()
                    (_, _, present), _ = CA._load_client_data(fake, ctxs[i])
                res.append(
                    evaluate_client(
                        ctxs[i],
                        arrays,
                        (mu, ids),
                        test_loader,
                        seen,
                        new,
                        device,
                        inc,
                        present,
                    )
                )
            ret = client_retention(ctxs, arrays, inc, proto_bytes, rnd)
            row = {
                k: (
                    float(np.nanmean([r[k] for r in res if k in r]))
                    if any(k in r for r in res)
                    else float("nan")
                )
                for k in set().union(*[r.keys() for r in res])
            }
            row.update(ret)
            row.update(
                arm=arm,
                seed=seed,
                step=step + 1,
                round=rnd,
                secs=round(time.time() - t0, 1),
            )
            m = replies[0].content["metrics"]
            row["der_modules"] = float(m.get("der_modules", 0.0))
            row["global_blocks"] = float(len(inc.blocks))
            row["inc_accepted"] = float(inc.n_accepted)
            row["inc_rejected"] = float(inc.n_rejected)
            row["inc_reverted"] = float(inc.n_reverted)
            row["params_local"] = float(m.get("der_params", 0.0))
            rows.append(row)
            print(
                f"[{arm} s{seed}] step {step + 1}: acc={row['acc']:.3f} old={row['acc_old']:.3f} "
                f"new={row['acc_new']:.3f} shared={row['shared_acc']:.3f} "
                f"present={row.get('acc_present', float('nan')):.3f} absent={row.get('acc_absent', float('nan')):.3f} "
                f"| client seen={row['ret_seen']:.3f}/{row['ret_seen_g']:.3f} old={row['ret_old']:.3f}/{row['ret_old_g']:.3f} new={row['ret_new']:.3f}/{row['ret_new_g']:.3f} (local/shared) "
                f"modules={row['der_modules']:.0f} gblocks={row['global_blocks']:.0f} "
                f"(acc/rej/rev={row['inc_accepted']:.0f}/{row['inc_rejected']:.0f}/{row['inc_reverted']:.0f}) ({row['secs']}s)",
                flush=True,
            )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="der", help="|".join(ARMS) + "|all")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--mode", choices=["class-il", "dirichlet"], default="class-il")
    ap.add_argument(
        "--class-order", choices=["sequential", "random"], default="sequential"
    )
    ap.add_argument("--class-order-seed", type=int, default=0)
    ap.add_argument(
        "--alpha", type=float, default=0.5, help="dirichlet mode: concentration"
    )
    ap.add_argument(
        "--rounds", type=int, default=24, help="dirichlet mode: total rounds"
    )
    ap.add_argument(
        "--eval-every", type=int, default=6, help="dirichlet mode: eval period"
    )
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--classes-per-step", type=int, default=3)
    ap.add_argument("--rounds-per-step", type=int, default=3)
    ap.add_argument("--local-epochs", type=int, default=2)
    ap.add_argument("--clients", type=int, default=5)
    ap.add_argument("--tau", type=float, default=30.0)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--block-dim", type=int, default=32)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    arms = list(ARMS) if args.arm == "all" else args.arm.split(",")
    all_rows = []
    for arm in arms:
        for seed in args.seeds:
            all_rows += run(arm, seed, args)
    if args.out:
        Path(args.out).write_text(json.dumps(all_rows, indent=1))
    # summary: mean over seeds
    print("\n== summary (mean over seeds)")
    for arm in arms:
        for step in range(
            1,
            (args.steps if args.mode == "class-il" else args.rounds // args.eval_every)
            + 1,
        ):
            sel = [r for r in all_rows if r["arm"] == arm and r["step"] == step]
            if sel:
                m = {
                    k: np.nanmean([r.get(k, float("nan")) for r in sel])
                    for k in (
                        "acc",
                        "acc_old",
                        "old_cond",
                        "acc_new",
                        "shared_acc",
                        "acc_present",
                        "acc_absent",
                        "ret_seen",
                        "ret_seen_g",
                        "ret_old",
                        "ret_old_g",
                        "ret_new",
                        "ret_new_g",
                    )
                }
                print(
                    f"{arm:9s} step {step}: "
                    + "  ".join(f"{k}={v:.3f}" for k, v in m.items())
                )


if __name__ == "__main__":
    main()
