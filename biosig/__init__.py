"""BioSignal Analysis Suite reference implementation."""

__version__ = "0.4.0"

from .contracts import AnalysisPlan, AnalysisRequest, Signal  # noqa: F401
from .orchestrator import Orchestrator, RunResult  # noqa: F401
from .registry import get_registry  # noqa: F401