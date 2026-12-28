from flwr.serverapp.strategy import FedProx

from src.server.FclStrategyMixin import FclStrategyMixin


class FedProxStrategy(FclStrategyMixin, FedProx):
    """FedProx + prototype aggregation + DER-block incorporation."""
