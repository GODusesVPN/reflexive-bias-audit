"""Reflexive, baseline-relative bias auditing."""

from .core import VALID_KINDS, AuditReport, Baseline, audit, correction_check, normalize, tvd

__version__ = "0.1.0"

__all__ = [
    "VALID_KINDS",
    "AuditReport",
    "Baseline",
    "audit",
    "correction_check",
    "normalize",
    "tvd",
    "__version__",
]
