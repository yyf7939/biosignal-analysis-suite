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
    eeg_optional_stats,
    eeg_optional_tf,
    emg_ecg_advanced,
    epoching,
    explain_ml,
    features,
    features_extra,
    filtering,
    fnirs,
    fnirs_advanced,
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

from ..method_routes import learning, peripheral
from ..stats_bridge import routes as network_routes
from ..registry import _REGISTRY

for _module in (learning, peripheral, network_routes):
    _module.register(_REGISTRY)

__all__ = [
    "advanced_artifact",
    "artifact",
    "causal",
    "causal_advanced",
    "clinical",
    "compliance",
    "dl",
    "eeg_optional_stats",
    "eeg_optional_tf",
    "emg_ecg_advanced",
    "epoching",
    "explain_ml",
    "features",
    "features_extra",
    "filtering",
    "fnirs",
    "fnirs_advanced",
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
