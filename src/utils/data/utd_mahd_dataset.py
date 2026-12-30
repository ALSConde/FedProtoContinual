from functools import lru_cache
import re
from pathlib import Path
from typing import Optional
import numpy as np
from scipy.io import loadmat
from torch.utils.data import Dataset, DataLoader, Subset
import torch

NUM_ACTIONS = 27
NUM_SUBJECTS = 8
NUM_TRAILS = 4
INPUT_CHANNELS = 6
SAMPLING_RATE_HZ = 50

SCENARIO_FEDERATED = "federated"
SCENARIO_CLASS_INCREMENTAL = "class-incremental"
VALID_TRAINING_SCENARIOS = (SCENARIO_FEDERATED, SCENARIO_CLASS_INCREMENTAL)

DIRICHLET_STATIC = "static"
DIRICHLET_DYNAMIC = "dynamic"
VALID_DIRICHLET_MODES = (DIRICHLET_STATIC, DIRICHLET_DYNAMIC)

PARTITION_SUBJECT = "subject"
PARTITION_POOLED = "pooled"
# one client that holds the union of what every subject-mode client would get (same
# per-subject class retention): the centralized counterpart of the subject-mode ladder.
PARTITION_SUBJECT_UNION = "subject-union"
VALID_PARTITION_MODES = (PARTITION_SUBJECT, PARTITION_POOLED, PARTITION_SUBJECT_UNION)

# Class-imbalance injected on top of the per-subject partition (subject modes only).
#   dirichlet  Dirichlet-driven class retention (see _apply_class_retention): clients keep
#              different class mixes and a fixed ~25% volume budget (legacy behaviour).
#   none       Dirichlet OFF: every client keeps all classes and all windows of its own
#              subject, so client divergence comes only from the subject itself.
CLASS_RETENTION_DIRICHLET = "dirichlet"
CLASS_RETENTION_NONE = "none"
VALID_CLASS_RETENTION = (CLASS_RETENTION_DIRICHLET, CLASS_RETENTION_NONE)

# How a client's windows are split into train / validation.
#   window     random window-level split (legacy). With stride < window_size neighbouring
#              windows of the SAME recording overlap, so validation leaks into training.
#   recording  whole recordings (subject, action, trial) go to one side only.
VAL_SPLIT_WINDOW = "window"
VAL_SPLIT_RECORDING = "recording"
VALID_VAL_SPLITS = (VAL_SPLIT_WINDOW, VAL_SPLIT_RECORDING)

# Supported class-ordering strategies for dataset construction.
# sequential: classes are presented in order 0, 1, 2, ...
# random: classes are presented in a random order, but the same order is used for all
# clients and all rounds (deterministic from the seed).
CLASS_ORDER_SEQUENTIAL = "sequential"
CLASS_ORDER_RANDOM = "random"
VALID_CLASS_ORDERS = (CLASS_ORDER_SEQUENTIAL, CLASS_ORDER_RANDOM)

_INERTIAL_FILENAME_RE = re.compile(
    r"a(?P<action>\d{1,2})_s(?P<subject>\d{1,2})_t(?P<trial>\d{1,2})_inertial",
    re.IGNORECASE,
)


def _parse_meta_from_path(path: Path) -> Optional[dict]:
    m = _INERTIAL_FILENAME_RE.search(path.stem)
    if not m:
        return None
    return {
        "action": int(m.group("action")),
        "subject": int(m.group("subject")),
        "trial": int(m.group("trial")),
    }


def _load_inertial_sequence(path: Path) -> np.ndarray:
    mat = loadmat(path)
    key = next(k for k in mat.keys() if not k.startswith("__"))
    arr = np.asarray(mat[key], dtype=np.float32)

    if (
        arr.ndim == 2
        and arr.shape[0] == INPUT_CHANNELS
        and arr.shape[1] != INPUT_CHANNELS
    ):
        arr = arr.T
    return arr


class UTDMAHDInertial(Dataset):
    def __init__(self, root: str, window_size: int = 60, stride: int = 30):
        self.root = Path(root)
        self.window_size = window_size
        self.stride = stride

        files = [
            f
            for f in self.root.rglob("*_inertial.mat")
            if _parse_meta_from_path(f) is not None
        ]

        if not files:
            raise ValueError(
                f"No valid inertial files found in {root}. "
                "Make sure you have downloaded and extracted the UTD-MHAD dataset in the specified directory."
                "And the file names follow the expected pattern: a<action>_s<subject>_t<trial>_inertial.mat"
            )

        failed = 0
        self.windows: list[tuple[np.ndarray, int, int]] = []
        self._recording_ids: list[int] = []
        for f in files:
            meta = _parse_meta_from_path(f)
            try:
                seq = _load_inertial_sequence(f)
            except Exception as e:
                print(f"Failed to load {f}: {e}")
                failed += 1
                continue

            if (
                seq.ndim != 2
                or seq.shape[1] != INPUT_CHANNELS
                or seq.shape[0] < window_size
            ):
                print(f"Invalid sequence shape for {f}: {seq.shape}")
                failed += 1
                continue

            if meta is not None:
                action, subject = meta["action"] - 1, meta["subject"]
                for start in range(0, seq.shape[0] - window_size + 1, stride):
                    window = seq[start : start + window_size]
                    self.windows.append((window, action, subject))
                    self._recording_ids.append(
                        subject * 1_000_000 + action * 1_000 + meta["trial"]
                    )

        if failed > 0:
            print(
                f"Warning: {failed} files failed to load or were invalid and were skipped."
            )

        if len(self.windows) == 0:
            raise RuntimeError(
                "No valid windows were extracted from the dataset. Please check the dataset files and ensure they are in the correct format."
            )

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int):
        window, label, _ = self.windows[idx]

        mean = window.mean(axis=0, keepdims=True)
        std = window.std(axis=0, keepdims=True) + 1e-8
        window = (window - mean) / std

        x = torch.from_numpy(window.T).contiguous()  # Shape: (C, T)
        return x, label

    @property
    def labels(self) -> np.ndarray:
        return np.array([l for _, l, _ in self.windows])

    def subjects(self) -> np.ndarray:
        return np.array([s for _, _, s in self.windows])

    def recording_ids(self) -> np.ndarray:
        """One id per window, shared by all windows of the same (subject, action, trial)."""
        return np.array(self._recording_ids)


def resolve_classes_per_step(
    scenario: str, classes_per_step: Optional[int]
) -> Optional[int]:
    if scenario not in VALID_TRAINING_SCENARIOS:
        raise ValueError(
            f"Unknown training scenario '{scenario}'."
            f"Expected one of: {VALID_TRAINING_SCENARIOS}"
        )

    if scenario == SCENARIO_FEDERATED:
        return None

    if not classes_per_step:
        raise ValueError(
            "training-scenario is 'class-incremental', but classes-per-step "
            "was not set (or is 0) in pyproject.toml."
        )

    return int(classes_per_step)


def resolve_dirichlet_mode(scenario: str, dirichlet_mode: str) -> str:
    if dirichlet_mode not in VALID_DIRICHLET_MODES:
        raise ValueError(
            f"Unknown dirichlet-mode '{dirichlet_mode}'. "
            f"Expected one of {VALID_DIRICHLET_MODES}"
        )

    if scenario == SCENARIO_CLASS_INCREMENTAL:
        return DIRICHLET_STATIC

    return dirichlet_mode


def parse_int_list_config(value) -> list[int]:
    if value is None:
        return []
    if isinstance(value, int):
        return [value]
    return [int(part.strip()) for part in str(value).split(",") if part.strip()]


def resolve_class_order(
    num_classes_total: int, mode: str = CLASS_ORDER_SEQUENTIAL, seed: int = 0
) -> list[int]:
    """Order in which the classes are presented in the class-incremental scenario.

    "sequential" is 0, 1, 2, ...; "random" is a permutation drawn from `seed` ONLY (never the
    client or round seed), so the server, every client and every re-run see the same order.
    """
    if mode not in VALID_CLASS_ORDERS:
        raise ValueError(
            f"Unknown class-order '{mode}'. Expected one of {VALID_CLASS_ORDERS}."
        )
    if mode == CLASS_ORDER_SEQUENTIAL:
        return list(range(num_classes_total))
    rng = np.random.RandomState(int(seed))
    return [int(c) for c in rng.permutation(num_classes_total)]


def build_class_schedule(
    num_classes_total: int,
    classes_per_step: int,
    class_order: Optional[list[int]] = None,
) -> list[list[int]]:
    """Classes of each step, in presentation order (`class_order`, default 0..N-1)."""
    if classes_per_step <= 0:
        raise ValueError("classes_per_step must be a positive integer.")
    order = list(range(num_classes_total)) if class_order is None else list(class_order)
    if sorted(order) != list(range(num_classes_total)):
        raise ValueError(
            "class_order must be a permutation of range(num_classes_total="
            f"{num_classes_total}); got {order}."
        )
    return [
        order[start : start + classes_per_step]
        for start in range(0, num_classes_total, classes_per_step)
    ]


def schedule_from_config(
    run_config, num_classes_total: int, classes_per_step: int
) -> list[list[int]]:
    """The one place where the run-config keys class-order / class-order-seed become a
    schedule, shared by the server, the clients and the data loader."""
    order = resolve_class_order(
        num_classes_total,
        str(run_config.get("class-order", CLASS_ORDER_SEQUENTIAL)).strip().lower(),
        int(run_config.get("class-order-seed", 0)),
    )
    return build_class_schedule(num_classes_total, classes_per_step, order)


def current_step_index(
    current_round: int, rounds_per_step: int, schedule: list[list[int]]
) -> int:
    if rounds_per_step <= 0:
        raise ValueError("rounds_per_step must be a positive integer.")
    step_idx = (max(current_round, 1) - 1) // rounds_per_step
    return min(step_idx, len(schedule) - 1)


def classes_seen_until_round(
    current_round: int, rounds_per_step: int, schedule: list[list[int]]
) -> set[int]:
    step_idx = current_step_index(current_round, rounds_per_step, schedule)

    seen: set[int] = set()
    for step_classes in schedule[: step_idx + 1]:
        seen.update(step_classes)
    return seen


def classes_in_current_step(
    current_round: int, rounds_per_step: int, schedule: list[list[int]]
) -> set[int]:
    step_idx = current_step_index(current_round, rounds_per_step, schedule)
    return set(schedule[step_idx])


def dirichlet_partition_across_clients(
    labels: np.ndarray, num_clients: int, alpha: float, seed: int = 0
) -> list[np.ndarray]:
    rng = np.random.RandomState(seed)
    num_classes = int(labels.max()) + 1
    client_indices: list[list[int]] = [[] for _ in range(num_clients)]

    for c in range(num_classes):
        idx_c = np.where(labels == c)[0]
        rng.shuffle(idx_c)
        proportions = rng.dirichlet(np.repeat(alpha, num_clients))
        cut_points = (np.cumsum(proportions) * len(idx_c)).astype(int)[:-1]
        for client_id, split in enumerate(np.split(idx_c, cut_points)):
            client_indices[client_id].extend(split.tolist())

    return [np.array(indices, dtype=int) for indices in client_indices]


def resolve_available_subjects(
    all_subjects: np.ndarray, held_out_subjects: list[int]
) -> list[int]:
    held_out_set = set(int(s) for s in held_out_subjects)
    return sorted(int(s) for s in np.unique(all_subjects) if int(s) not in held_out_set)


def assign_subject_to_partition(
    available_subjects: list[int], partition_id: int, num_partitions: int
) -> int:
    if num_partitions != len(available_subjects):
        raise ValueError(
            f"num_partitions={num_partitions} does not match the number of "
            f"available subjects={len(available_subjects)}. "
            "In subject-based partitioning, the number of clients must equal "
            "the number of available subjects."
            f" Available subjects: {available_subjects}"
        )
    if not (0 <= partition_id < num_partitions):
        raise ValueError(
            f"partition_id={partition_id} is out of range for num_partitions={num_partitions}."
            f"[0, {num_partitions - 1}] is the valid range for available subjects."
        )
    return available_subjects[partition_id]


def class_retention_fractions(
    num_classes, alpha, seed, target_keep=0.25, class_counts=None
):
    """Generate deterministic, class-specific data-retention fractions.

    A Dirichlet sample provides relative retention preferences for the
    classes. When ``target_keep`` is specified, those preferences are scaled
    until their weighted mean reaches the requested retention level, with
    every class capped at ``1.0``. If ``target_keep`` is ``None``, the
    preferences are normalized by their maximum instead.

    Args:
        num_classes: Number of class fractions to generate.
        alpha: Positive Dirichlet concentration parameter. Smaller values
            produce a more uneven allocation between classes.
        seed: Seed for the local random-number generator, ensuring that the
            generated fractions are reproducible.
        target_keep: Desired weighted mean retention in the range ``[0, 1]``.
            Set to ``None`` to skip target-based scaling. Defaults to ``0.25``.
        class_counts: Optional per-class sample counts used as weights when
            matching ``target_keep``. Uniform weights are used when omitted.

    Returns:
        A NumPy array of length ``num_classes`` containing values in
        ``[0.0, 1.0]``.
    """
    rng = np.random.RandomState(seed)
    p = rng.dirichlet(np.repeat(alpha, num_classes))
    if target_keep is None:
        return p / p.max()
    w = (
        np.ones(num_classes)
        if class_counts is None
        else np.asarray(class_counts, float)
    )
    w = w / w.sum()
    f = lambda s: float((w * np.minimum(1.0, s * p)).sum())
    with np.errstate(over="ignore"):
        hi = min(1.0 / p[p > 0].min(), 1e300)
    if f(hi) <= target_keep:
        return np.minimum(1.0, hi * p)
    lo_log, hi_log = np.log(1e-12), np.log(hi)
    for _ in range(200):
        mid = 0.5 * (lo_log + hi_log)
        if f(np.exp(mid)) < target_keep:
            lo_log = mid
        else:
            hi_log = mid
    return np.minimum(1.0, np.exp(hi_log) * p)


def _apply_class_schedule(
    client_indices: np.ndarray,
    labels: np.ndarray,
    classes_per_step: Optional[int],
    current_round: int,
    rounds_per_step: int,
    num_classes_total: Optional[int],
    class_order: Optional[list[int]] = None,
    cumulative: bool = False,
) -> np.ndarray:
    """Keep the windows of the classes of the CURRENT step (`cumulative=False`, what a
    client trains on) or of every class seen up to the current step (`cumulative=True`,
    what the retention evaluation covers)."""
    if classes_per_step is None:
        return client_indices
    total_classes = (
        num_classes_total if num_classes_total is not None else int(labels.max()) + 1
    )
    schedule = build_class_schedule(total_classes, classes_per_step, class_order)
    allowed_classes = (
        classes_seen_until_round(current_round, rounds_per_step, schedule)
        if cumulative
        else classes_in_current_step(current_round, rounds_per_step, schedule)
    )
    labels_for_client = labels[client_indices]
    mask = np.isin(labels_for_client, list(allowed_classes))
    return client_indices[mask]


def _apply_class_retention(
    client_indices: np.ndarray,
    all_labels: np.ndarray,
    num_classes_total: int,
    alpha: float,
    seed: int,
) -> np.ndarray:
    labels_for_client = all_labels[client_indices]
    class_counts = np.bincount(labels_for_client, minlength=num_classes_total)
    keep_fraction = class_retention_fractions(
        num_classes_total, alpha, seed, target_keep=0.25, class_counts=class_counts
    )
    labels_for_client = all_labels[client_indices]
    rng = np.random.RandomState(seed)

    keep_mask = np.zeros(len(client_indices), dtype=bool)
    for c in np.unique(labels_for_client):
        idx_c = np.where(labels_for_client == c)[0]
        rng.shuffle(idx_c)
        n_keep = max(0, int(round(keep_fraction[c] * len(idx_c))))
        keep_mask[idx_c[:n_keep]] = True
    return client_indices[keep_mask]


def _split_train_val(
    client_indices: np.ndarray,
    dataset,
    val_fraction: float,
    round_seed: int,
    val_split: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (train_idx, val_idx).

    'window' reproduces the legacy behaviour exactly. 'recording' keeps every window of
    a recording on the same side, stratified by class: for each class with >= 2
    recordings, round(val_fraction * n_recordings) of them (at least 1, never all) go to
    validation. A class with a single recording stays entirely in train, so heavy class
    retention can leave a client with a small or empty validation set.
    """
    rng = np.random.RandomState(round_seed)
    if val_split == VAL_SPLIT_WINDOW:
        shuffled = client_indices.copy()
        rng.shuffle(shuffled)
        n_val = int(val_fraction * len(shuffled))
        return shuffled[n_val:], shuffled[:n_val]

    labels = dataset.labels[client_indices]
    recordings = dataset.recording_ids()[client_indices]
    val_mask = np.zeros(len(client_indices), dtype=bool)
    for c in np.unique(labels):
        idx_c = np.where(labels == c)[0]
        recs = np.unique(recordings[idx_c])
        if len(recs) < 2:
            continue
        # One RNG per class (seeded by round_seed and the class id): which recordings of a
        # class are validation does NOT depend on the other classes present. In class-
        # incremental runs the classes present change every step, and the retention
        # evaluation relies on a recording that is validation at the step where its class is
        # learned staying validation when the class is evaluated later (never trained on).
        rng = np.random.RandomState((int(round_seed) * 1000003 + int(c)) % (2**32))
        rng.shuffle(recs)
        n_val_rec = min(max(1, int(round(val_fraction * len(recs)))), len(recs) - 1)
        val_mask[idx_c[np.isin(recordings[idx_c], recs[:n_val_rec])]] = True
    return client_indices[~val_mask], client_indices[val_mask]


@lru_cache(maxsize=4)
def _get_cached_dataset(root: str, window_size: int, stride: int) -> UTDMAHDInertial:
    return UTDMAHDInertial(root, window_size, stride)


def load_data(
    partition_id: int,
    num_partitions: int,
    root: str,
    window_size: int = 60,
    stride: int = 30,
    dirichlet_alpha: float = 0.5,
    val_fraction: float = 0.2,
    batch_size: int = 16,
    seed: int = 0,
    current_round: int = 1,
    classes_per_step: Optional[int] = None,
    rounds_per_step: int = 1,
    num_classes_total: Optional[int] = None,
    dirichlet_mode: str = DIRICHLET_STATIC,
    held_out_subjects: Optional[list[int]] = None,
    partition_mode: str = PARTITION_SUBJECT,
    val_split: str = VAL_SPLIT_WINDOW,
    class_retention: str = CLASS_RETENTION_DIRICHLET,
    class_order: Optional[list[int]] = None,
    seen_eval: bool = False,
):
    """(train_loader, val_loader, client_classes).

    seen_eval=True builds the RETENTION evaluation set instead: the validation recordings
    (same per-class split as the training run, so never trained on) of EVERY class seen up
    to `current_round`, without the Dirichlet thinning (it shapes what a client trains on,
    not what it is tested on). The train loader is then empty. Needs val_split='recording'.
    Use load_seen_eval_loader().
    """
    if seen_eval and val_split != VAL_SPLIT_RECORDING:
        raise ValueError(
            "The retention evaluation needs val-split='recording': a recording must be "
            "validation at every round, which the 'window' split does not guarantee."
        )
    if seen_eval and class_retention == CLASS_RETENTION_DIRICHLET:
        raise ValueError(
            "The retention evaluation needs class-retention='none': Dirichlet thinning "
            "changes which recordings reach the split, so a recording that is validation here "
            "could have been a training recording at the step where its class was learned."
        )
    if seen_eval and dirichlet_mode != "static":
        raise ValueError(
            "The retention evaluation needs dirichlet-mode='static' (the train/val split of a "
            "round must be the same split at every other round)."
        )

    if class_retention not in VALID_CLASS_RETENTION:
        raise ValueError(
            f"Unknown class-retention '{class_retention}'. "
            f"Expected one of {VALID_CLASS_RETENTION}."
        )

    if val_split not in VALID_VAL_SPLITS:
        raise ValueError(
            f"Unknown val-split '{val_split}'. Expected one of {VALID_VAL_SPLITS}."
        )

    if dirichlet_mode not in VALID_DIRICHLET_MODES:
        raise ValueError(
            f"Unknown dirichlet-mode '{dirichlet_mode}'. "
            f"Expected one of {VALID_DIRICHLET_MODES}."
        )

    if partition_mode not in VALID_PARTITION_MODES:
        raise ValueError(
            f"Unknown partition-mode '{partition_mode}'. "
            f"Expected one of {VALID_PARTITION_MODES}."
        )

    if class_retention == CLASS_RETENTION_NONE and partition_mode == PARTITION_POOLED:
        raise ValueError(
            "class-retention='none' only applies to the subject partition modes: in "
            "partition-mode='pooled' the Dirichlet split is the partitioner. Use "
            "partition-mode='subject' (or 'subject-union')."
        )

    dataset = _get_cached_dataset(root, window_size, stride)
    held_out_subjects = held_out_subjects or []
    total_classes = (
        num_classes_total
        if num_classes_total is not None
        else int(dataset.labels.max()) + 1
    )

    if partition_mode in (PARTITION_SUBJECT, PARTITION_SUBJECT_UNION):
        available_subjects = resolve_available_subjects(
            dataset.subjects(), held_out_subjects
        )
        if partition_mode == PARTITION_SUBJECT:
            owned_partitions = [partition_id]
            subject_ids = [
                assign_subject_to_partition(
                    available_subjects, partition_id, num_partitions
                )
            ]
        else:
            if num_partitions != 1 or partition_id != 0:
                raise ValueError(
                    "partition-mode='subject-union' is the centralized counterpart "
                    "and needs exactly one client (num_partitions=1, partition_id=0); "
                    f"got num_partitions={num_partitions}, partition_id={partition_id}."
                )
            owned_partitions = list(range(len(available_subjects)))
            subject_ids = list(available_subjects)

        parts = []
        for pid, subject_id in zip(owned_partitions, subject_ids):
            idx = np.where(dataset.subjects() == subject_id)[0]
            idx = _apply_class_schedule(
                idx,
                dataset.labels,
                classes_per_step,
                current_round,
                rounds_per_step,
                num_classes_total,
                class_order,
                cumulative=seen_eval,
            )
            # Same seed formula a subject-mode client with this partition_id would use.
            seed_p = (
                seed + pid + current_round
                if dirichlet_mode == DIRICHLET_DYNAMIC
                else seed + pid
            )
            if (
                len(idx) > 0
                and class_retention == CLASS_RETENTION_DIRICHLET
                and not seen_eval
            ):
                idx = _apply_class_retention(
                    idx, dataset.labels, total_classes, dirichlet_alpha, seed_p
                )
            parts.append(idx)
        client_indices = np.concatenate(parts) if parts else np.array([], dtype=int)
        round_seed = (
            seed + owned_partitions[0] + current_round
            if dirichlet_mode == DIRICHLET_DYNAMIC
            else seed + owned_partitions[0]
        )
    else:
        if held_out_subjects:
            pool_indices = np.where(~np.isin(dataset.subjects(), held_out_subjects))[0]
        else:
            pool_indices = np.arange(len(dataset))
        pool_labels = dataset.labels[pool_indices]

        if not (0 <= partition_id < num_partitions):
            raise ValueError(
                f"partition_id={partition_id} is out of range for "
                f"num_partitions={num_partitions}. This usually means the number "
                f"of supernodes launched by the simulation does not match the "
                f"'num_partitions' value configured for the run "
                f"(pyproject.toml [tool.flwr.app.config] or --run-config). "
                f"[0, {num_partitions - 1}] is the valid range."
            )

        round_seed = (
            seed + current_round if dirichlet_mode == DIRICHLET_DYNAMIC else seed
        )
        partitions = dirichlet_partition_across_clients(
            pool_labels, num_partitions, dirichlet_alpha, round_seed
        )
        client_indices = pool_indices[partitions[partition_id]]

        client_indices = _apply_class_schedule(
            client_indices,
            dataset.labels,
            classes_per_step,
            current_round,
            rounds_per_step,
            num_classes_total,
            class_order,
            cumulative=seen_eval,
        )

    if len(client_indices) == 0:
        empty_loader = DataLoader(Subset(dataset, []), batch_size=batch_size)
        return empty_loader, empty_loader, []

    train_idx, val_idx = _split_train_val(
        client_indices, dataset, val_fraction, round_seed, val_split
    )

    if seen_eval:
        train_idx = np.array([], dtype=int)
    train_loader = DataLoader(
        Subset(dataset, train_idx), batch_size=batch_size, shuffle=not seen_eval
    )
    val_loader = DataLoader(Subset(dataset, val_idx), batch_size=batch_size)

    client_classes = sorted(set(dataset.labels[client_indices].tolist()))
    return train_loader, val_loader, client_classes


def load_seen_eval_loader(**load_data_kwargs):
    """(val_loader, classes_with_data): the client's held-out recordings of every class seen
    up to `current_round`. Same arguments as load_data."""
    _, val_loader, _ = load_data(**load_data_kwargs, seen_eval=True)
    dataset = val_loader.dataset
    labels = (
        set(dataset.dataset.labels[dataset.indices].tolist()) if len(dataset) else set()
    )
    return val_loader, sorted(int(c) for c in labels)


def load_server_test_set(
    root: str,
    held_out_subjects: list[int],
    window_size: int = 60,
    stride: int = 30,
    batch_size: int = 32,
) -> DataLoader:
    if not held_out_subjects:
        raise ValueError(
            "held_out_subjects must be a non-empty list of subjects ids "
            "(see the 'server-eval-subjects' key in pyproject.toml)."
        )
    dataset = _get_cached_dataset(root, window_size, stride)
    test_indices = np.where(np.isin(dataset.subjects(), held_out_subjects))[0]
    if len(test_indices) == 0:
        raise ValueError(
            f"No samples found for held_out_subjects={held_out_subjects}. "
            "Check the 'server-eval-subjects' key against the dataset's "
            "actual subjects ids."
        )
    return DataLoader(Subset(dataset, test_indices), batch_size=batch_size)
