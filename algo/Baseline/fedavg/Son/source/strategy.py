"""Flower Server strategy for FedAvg inheriting from ``MyCustomStrategy``."""

from common.strategy import MyCustomStrategy


class FedAvgStrategy(MyCustomStrategy):
    """Standard FedAvg aggregation with dynamic ``data_seed`` policy support."""

    pass
