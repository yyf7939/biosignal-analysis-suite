"""Built-in capability modules.

Import order is irrelevant; registration happens through the ``register``
decorator.  Third-party modules can register additional capabilities without
touching the planner.
"""

from . import (  # noqa: F401
    advanced_artifact,
    artifact,
    causal,
    causal_advanced,
    clinical,
    compliance,
    dl,
    emg_ecg_advanced,
    epoching,
    explain_ml,
    features,
    features_extra,
    filtering,
    fusion_dl,
    ml,
    network_advanced,
    preprocess,
    qc,
    reduction,
    report,
    spatial_advanced,
    spectral_advanced,
    stats,
    timefreq,
    viz,
)

__all__ = [
    "advanced_artifact",
    "artifact",
    "causal",
    "causal_advanced",
    "clinical",
    "compliance",
    "dl",
    "emg_ecg_advanced",
    "epoching",
    "explain_ml",
    "features",
    "features_extra",
    "filtering",
    "fusion_dl",
    "ml",
    "network_advanced",
    "preprocess",
    "qc",
    "reduction",
    "report",
    "spatial_advanced",
    "spectral_advanced",
    "stats",
    "timefreq",
    "viz",
]