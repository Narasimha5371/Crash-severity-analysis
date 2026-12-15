"""
Evaluation metrics and cross-architecture benchmarking.
"""
from .metrics import evaluate_model_performance
from .benchmark import run_comparative_benchmark

__all__ = ["evaluate_model_performance", "run_comparative_benchmark"]
