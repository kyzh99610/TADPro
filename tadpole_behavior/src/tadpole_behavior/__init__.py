"""Post-tracking behavioural analysis for single Xenopus tadpole assays."""

from .arena import Arena, ArenaLayout, Zone
from .config import AnalysisParams
from .io import PoseData, load_predictions
from .pipeline import analyze_batch, analyze_pose, analyze_trial

__version__ = "0.2.0"
__all__ = [
    "Arena", "ArenaLayout", "Zone", "AnalysisParams", "PoseData", "load_predictions",
    "analyze_trial", "analyze_pose", "analyze_batch",
]
