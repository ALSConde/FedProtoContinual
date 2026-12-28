"""Server behaviour shared by the FedAvg and FedProx strategies.

Adds to a Flower strategy: the aggregation of the class prototypes of the shared embedding
(PrototypeAggregator, with the optional semantic-drift update of the old ones) and the
incorporation of DER blocks (DerIncorporationState). The class must be placed BEFORE the
Flower strategy in the bases, so that its methods wrap the strategy's.
"""

import pickle
from typing import Iterable, Optional

from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord
from flwr.serverapp import Grid

from src.server.DerIncorporation import DerIncorporationState
from src.server.PrototypeAggregator import PrototypeAggregator, collect_old_proto_drift


class FclStrategyMixin:
    def __init__(
        self,
        embedding_dim: int,
        tau: float = 100.0,
        old_tau: Optional[float] = None,
        candidacy_quorum: float = 0.5,
        incorporation_monitor_rounds: int = 3,
        incorporation_degrade_tolerance: float = 0.02,
        incorporation_baseline_window: int = 3,
        enable_incorporation: bool = False,
        der_incorporation_options: Optional[dict] = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.proto_aggregator = PrototypeAggregator(
            embedding_dim=embedding_dim, tau=tau, old_tau=old_tau
        )
        self._latest_proto_bytes: Optional[bytes] = None
        self.der_incorporation = DerIncorporationState(
            enabled=enable_incorporation,
            quorum=candidacy_quorum,
            monitor_rounds=incorporation_monitor_rounds,
            degrade_tolerance=incorporation_degrade_tolerance,
            baseline_window=incorporation_baseline_window,
            **(der_incorporation_options or {}),
        )
        self.client_eval_history: list[dict] = []
        self.client_param_history: list[dict] = []

    def configure_train(
        self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid: Grid
    ) -> Iterable[Message]:
        config["server_round"] = server_round
        if self._latest_proto_bytes is not None:
            config["global_prototypes"] = self._latest_proto_bytes
        arrays = self.der_incorporation.on_configure_train(arrays, config)
        return super().configure_train(server_round, arrays, config, grid)

    def configure_evaluate(
        self, server_round: int, arrays: ArrayRecord, config: ConfigRecord, grid: Grid
    ) -> Iterable[Message]:
        config["server_round"] = server_round
        if self._latest_proto_bytes is not None:
            config["global_prototypes"] = self._latest_proto_bytes
        self.der_incorporation.on_configure_evaluate(arrays, config)
        return super().configure_evaluate(server_round, arrays, config, grid)

    def aggregate_train(
        self, server_round: int, replies: Iterable[Message]
    ) -> tuple[Optional[ArrayRecord], Optional[MetricRecord]]:
        replies = list(replies)
        arrays, metrics = super().aggregate_train(server_round, replies)

        client_stats = []
        for reply in replies:
            if not reply.has_content():
                continue
            config_record = reply.content.get("config")
            if config_record is None or "proto_stats" not in config_record:
                continue
            sum_h, counts, class_ids = pickle.loads(config_record["proto_stats"])
            if len(class_ids) > 0:
                client_stats.append((sum_h, counts, class_ids))

        drift_updates = collect_old_proto_drift(replies)
        if client_stats:
            self.proto_aggregator.aggregate(client_stats)
        if drift_updates:
            self.proto_aggregator.aggregate_drift(drift_updates)
        if client_stats or drift_updates:
            mu_all, ids_all = self.proto_aggregator.get_prototypes_raw()
            if len(ids_all) > 0:
                self._latest_proto_bytes = pickle.dumps((mu_all, ids_all))

        self.der_incorporation.on_aggregate_train(replies)

        if metrics is not None:
            entry: dict = {"round": int(server_round)}
            for key in metrics.keys():
                if str(key).startswith("params_"):
                    entry[key] = float(metrics[key])
            if len(entry) > 1:
                self.client_param_history.append(entry)
            if self.der_incorporation.enabled:
                for k, v in self.der_incorporation.metrics_snapshot().items():
                    metrics[k] = v
        return arrays, metrics

    def aggregate_evaluate(
        self, server_round: int, replies: Iterable[Message]
    ) -> Optional[MetricRecord]:
        replies = list(replies)
        metrics = super().aggregate_evaluate(server_round, replies)
        self.der_incorporation.on_aggregate_evaluate(replies, metrics)
        if metrics is not None and "eval_acc" in metrics:
            entry: dict = {"round": int(server_round)}
            for key in ("eval_acc", "eval_acc_global", "eval_loss"):
                if key in metrics:
                    entry[key] = float(metrics[key])
            self.client_eval_history.append(entry)
        return metrics
