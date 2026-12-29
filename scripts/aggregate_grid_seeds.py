import argparse
import csv
import math
import re
import statistics
import sys
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_grid_search import NON_HYPERPARAM_COLUMNS, _coerce

_VALID_STATUS = {"ok", "cached", None}
# not numeric outcomes worth averaging
_ID_COLUMNS = {"round", "worst_class_forgetting_id", "worst_class_bwt_id"}


def parse_seeds(spec: Optional[str]) -> Optional[set[int]]:
    """'101-105' or '101,103' or '101-103,110' -> {101, ...}; None -> no filter."""
    if not spec:
        return None
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.update(range(int(lo), int(hi) + 1))
        else:
            out.add(int(part))
    return out


def seed_of(path: Path) -> str:
    m = re.search(r"(\d+)\s*$", path.name)
    return m.group(1) if m else path.name


def find_grid_dirs(root: Path, seeds: Optional[set[int]]) -> list[Path]:
    dirs = sorted(
        (p for p in root.iterdir() if p.is_dir() and (p / "leaderboard.csv").exists()),
        key=lambda p: (len(seed_of(p)), seed_of(p)),
    )
    if seeds is not None:
        dirs = [p for p in dirs if seed_of(p).isdigit() and int(seed_of(p)) in seeds]
    return dirs


def load_rows(grid_dir: Path) -> list[dict[str, Any]]:
    with (grid_dir / "leaderboard.csv").open(newline="") as f:
        return [{k: _coerce(v) for k, v in row.items()} for row in csv.DictReader(f)]


def is_number(v: Any) -> bool:
    return (
        isinstance(v, (int, float))
        and not isinstance(v, bool)
        and not math.isnan(float(v))
    )


def fmt(v: Any, nd: int = 4) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    return statistics.fmean(values), (
        statistics.stdev(values) if len(values) > 1 else 0.0
    )


ignored_run_columns: list[str] = []  # filled by aggregate(), reported by main()


def aggregate(
    per_seed: dict[str, list[dict[str, Any]]],
    metric: str,
    minimize: bool,
    extra_metric_columns: set[str],
    require_all_seeds: bool = False,
) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    """Returns (hyperparameter columns, other numeric metric columns, per-configuration rows)."""
    exclude = NON_HYPERPARAM_COLUMNS | extra_metric_columns
    columns = {k for rows in per_seed.values() for r in rows for k in r}
    candidates = sorted(columns - exclude)

    # A column identifies a configuration only if it is SWEPT, i.e. takes more than one value
    # inside at least one seed's grid. Columns that are constant within every grid (fixed
    # overrides such as training-scenario, but also `seed` / `class-order-seed`, which differ
    # BETWEEN seed folders) describe the run, not the configuration: keeping them in the key
    # would put every seed in a group of its own.
    def swept(c: str) -> bool:
        return any(
            len({r.get(c) for r in rows if r.get(c) is not None}) > 1
            for rows in per_seed.values()
        )

    hp_cols = [c for c in candidates if swept(c)]
    run_level = [c for c in candidates if c not in hp_cols]
    ignored_run_columns[:] = run_level
    other_metrics = sorted(
        c
        for c in (columns & exclude)
        - {"trial", "trial_dir", "status", "error", metric}
        - _ID_COLUMNS
        if any(is_number(r.get(c)) for rows in per_seed.values() for r in rows)
    )

    seeds = list(per_seed)
    # config key -> seed -> row
    table: dict[tuple, dict[str, dict[str, Any]]] = {}
    for seed, rows in per_seed.items():
        for r in rows:
            if r.get("status") not in _VALID_STATUS or not is_number(r.get(metric)):
                continue
            key = tuple(r.get(c) for c in hp_cols)
            table.setdefault(key, {})[seed] = r

    if (
        require_all_seeds
    ):  # before ranking, so ranks and the reference only see full configs
        table = {k: v for k, v in table.items() if len(v) == len(per_seed)}

    # per-seed ranks (1 = best), over the configurations that have a value in that seed
    ranks: dict[tuple, dict[str, int]] = {k: {} for k in table}
    for seed in seeds:
        scored = sorted(
            ((float(v[seed][metric]), k) for k, v in table.items() if seed in v),
            key=lambda t: t[0],
            reverse=not minimize,
        )
        for pos, (_, k) in enumerate(scored, start=1):
            ranks[k][seed] = pos

    out: list[dict[str, Any]] = []
    for key, by_seed in table.items():
        vals = [float(by_seed[s][metric]) for s in seeds if s in by_seed]
        m, sd = mean_std(vals)
        row: dict[str, Any] = dict(zip(hp_cols, key))
        row.update(
            n=len(vals),
            mean=m,
            std=sd,
            min=min(vals),
            max=max(vals),
            rank=statistics.fmean(ranks[key].values()),
            top1=sum(1 for r in ranks[key].values() if r == 1),
        )
        for c in other_metrics:
            ov = [
                float(by_seed[s][c])
                for s in seeds
                if s in by_seed and is_number(by_seed[s].get(c))
            ]
            row[c] = statistics.fmean(ov) if ov else None
        for s in seeds:
            row[f"{metric}@{s}"] = float(by_seed[s][metric]) if s in by_seed else None
        row["_key"] = key
        out.append(row)

    out.sort(key=lambda r: r["mean"], reverse=not minimize)
    if out:
        ref = out[0]["_key"]
        for row in out:
            diffs = [
                float(table[row["_key"]][s][metric]) - float(table[ref][s][metric])
                for s in seeds
                if s in table[row["_key"]] and s in table[ref]
            ]
            if minimize:
                diffs = [
                    -d for d in diffs
                ]  # positive = better than the reference, always
            dm, ds = mean_std(diffs)
            row["d_best"] = dm
            row["d_best_std"] = ds
            row["ge_best"] = f"{sum(1 for d in diffs if d >= 0)}/{len(diffs)}"
    return hp_cols, other_metrics, out


def marginals(
    rows: list[dict[str, Any]], hp_cols: list[str], per_seed_cols: list[str]
) -> list[dict]:
    """Mean of the metric (over every configuration x seed that uses the value)."""
    out = []
    for hp in hp_cols:
        groups: dict[Any, list[float]] = {}
        for r in rows:
            groups.setdefault(r[hp], []).extend(
                float(r[c]) for c in per_seed_cols if r.get(c) is not None
            )
        if len(groups) < 2:
            continue  # not swept
        for value, vals in sorted(groups.items(), key=lambda kv: str(kv[0])):
            m, sd = mean_std(vals)
            out.append(
                {
                    "hyperparameter": hp,
                    "value": value,
                    "n": len(vals),
                    "mean": m,
                    "std": sd,
                }
            )
    return out


def print_table(
    rows: list[dict[str, Any]],
    columns: list[str],
    headers: Optional[dict] = None,
    plain: Optional[set] = None,
) -> None:
    """`plain` columns (hyperparameter values, counts) are printed as they are, the others
    with 4 decimals."""
    headers = headers or {}
    plain = plain or set()
    cells = [
        [str(r.get(c)) if c in plain else fmt(r.get(c)) for c in columns] for r in rows
    ]
    names = [headers.get(c, c) for c in columns]
    widths = [
        max(len(n), *(len(row[i]) for row in cells)) if cells else len(n)
        for i, n in enumerate(names)
    ]
    print("  ".join(n.ljust(w) for n, w in zip(names, widths)))
    print("  ".join("-" * w for w in widths))
    for row in cells:
        print("  ".join(c.ljust(w) for c, w in zip(row, widths)))


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Aggregate grid_search.py results over seeds.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--root",
        type=Path,
        help="folder holding one grid_search results dir per seed (seed_101, ...)",
    )
    src.add_argument(
        "--grid-dirs",
        type=Path,
        nargs="+",
        help="explicit list of grid_search results dirs",
    )
    ap.add_argument(
        "--seeds",
        default=None,
        help="only these seeds (with --root), e.g. 101-105 or 101,103",
    )
    ap.add_argument(
        "--metric",
        default="avg_inc_acc",
        help="ranking metric (a leaderboard.csv column)",
    )
    ap.add_argument(
        "--minimize", action="store_true", help="lower is better (e.g. avg_forgetting)"
    )
    ap.add_argument("--top-n", type=int, default=15)
    ap.add_argument(
        "--require-all-seeds",
        action="store_true",
        help="drop configurations that do not have a valid result in every seed",
    )
    ap.add_argument(
        "--extra-metric-columns",
        default="",
        help="comma-separated leaderboard columns to treat as metrics, not hyperparameters",
    )
    ap.add_argument(
        "--output",
        type=Path,
        default=None,
        help="CSV path (default <root>/aggregate_leaderboard.csv)",
    )
    args = ap.parse_args()

    grid_dirs = (
        find_grid_dirs(args.root, parse_seeds(args.seeds))
        if args.root
        else list(args.grid_dirs)
    )
    if not grid_dirs:
        sys.exit("No grid_search results found (looking for <dir>/leaderboard.csv).")
    per_seed: dict[str, list[dict[str, Any]]] = {}
    for d in grid_dirs:
        label = seed_of(d)
        if label in per_seed:
            sys.exit(
                f"Two result dirs map to the same seed label '{label}': pass them separately."
            )
        per_seed[label] = load_rows(d)
    print(
        f"Seeds: {', '.join(per_seed)}  ({len(per_seed)} runs)  |  metric: {args.metric} "
        f"({'lower' if args.minimize else 'higher'} is better)\n"
    )

    extra = {c.strip() for c in args.extra_metric_columns.split(",") if c.strip()}
    if not any(args.metric in r for rows in per_seed.values() for r in rows):
        sys.exit(f"Metric '{args.metric}' is not a column of the leaderboards.")
    hp_cols, other_metrics, rows = aggregate(
        per_seed, args.metric, args.minimize, extra, args.require_all_seeds
    )
    if not rows:
        sys.exit(
            "No configuration has a valid result in every seed."
            if args.require_all_seeds
            else "No valid trial (status ok/cached with a numeric metric) in any seed."
        )

    if ignored_run_columns:
        print(
            "Not part of the configuration key (constant inside each grid): "
            + ", ".join(ignored_run_columns)
            + "\n"
        )
    n_seeds = len(per_seed)
    incomplete = [r for r in rows if r["n"] < n_seeds]
    if incomplete and not args.require_all_seeds:
        print(
            f"warning: {len(incomplete)} configuration(s) are missing in some seed "
            f"(failed/absent trials); their mean uses fewer seeds (column n). "
            f"--require-all-seeds drops them.\n"
        )

    show = hp_cols + ["n", "mean", "std", "rank", "top1", "d_best", "ge_best"]
    shown = [
        c for c in other_metrics if c in ("server_eval_acc", "avg_forgetting", "bwt")
    ]
    print(
        f"Top {min(args.top_n, len(rows))} of {len(rows)} configurations (sorted by mean {args.metric}):\n"
    )
    print_table(
        rows[: args.top_n],
        show + shown,
        {"d_best": "d_best(mean)", "ge_best": ">=best"},
        plain=set(hp_cols) | {"n", "top1"},
    )

    seed_cols = [f"{args.metric}@{s}" for s in per_seed]
    marg = marginals(rows, hp_cols, seed_cols)
    if marg:
        print(
            f"\nMarginal effect of each swept hyperparameter value on {args.metric}:\n"
        )
        print_table(
            marg,
            ["hyperparameter", "value", "n", "mean", "std"],
            plain={"hyperparameter", "value", "n"},
        )

    out_path = args.output or ((args.root or Path(".")) / "aggregate_leaderboard.csv")
    fields = (
        hp_cols
        + [
            "n",
            "mean",
            "std",
            "min",
            "max",
            "rank",
            "top1",
            "d_best",
            "d_best_std",
            "ge_best",
        ]
        + other_metrics
        + seed_cols
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(
            {k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()}
            for r in rows
        )
    print(f"\nFull table written to {out_path}")


if __name__ == "__main__":
    main()
