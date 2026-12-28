from flwr.serverapp.strategy import FedAvg

from src.server.FclStrategyMixin import FclStrategyMixin


class FedAvgStrategy(FclStrategyMixin, FedAvg):
    """FedAvg + prototype aggregation + DER-block incorporation."""
