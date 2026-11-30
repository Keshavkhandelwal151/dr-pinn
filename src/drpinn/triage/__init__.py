"""Milestone 6: DR grade triage (MobileNetV3), quality checks, calibration, uncertainty, Grad-CAM.

`metrics`, `quality`, `report` and `decision` need only numpy/scipy. `model`,
`train` and `data` need PyTorch; their names are loaded on first use, so the
CPU-only steps (scripts/m13_pso_tune.py) work without PyTorch.
"""

from .metrics import (
    bootstrap_ci, confusion_matrix, expected_calibration_error, fit_temperature, macro_f1, normalised_entropy,
    per_class, quadratic_weighted_kappa, referable_probability, softmax, summarise, threshold_for_sensitivity,
)
from .quality import QualityReference, quality_metrics
from .report import OperatingPoint, choose_operating_point, triage_card

_NEEDS_TORCH = {"ARCHS": "model", "build_model": "model", "grad_cam": "model", "TriageConfig": "train",
                "load_triage": "train", "predict_logits": "train", "train_triage": "train"}

__all__ = [
    "ARCHS", "OperatingPoint", "QualityReference", "TriageConfig", "bootstrap_ci", "build_model",
    "choose_operating_point", "confusion_matrix", "expected_calibration_error", "fit_temperature", "grad_cam",
    "load_triage", "macro_f1", "normalised_entropy", "per_class", "predict_logits", "quadratic_weighted_kappa",
    "quality_metrics", "referable_probability", "softmax", "summarise", "threshold_for_sensitivity",
    "train_triage", "triage_card",
]


def __getattr__(name: str):
    if name in _NEEDS_TORCH:
        from importlib import import_module
        return getattr(import_module(f".{_NEEDS_TORCH[name]}", __name__), name)
    raise AttributeError(f"module 'drpinn.triage' has no attribute {name!r}")
