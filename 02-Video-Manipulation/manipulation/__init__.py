"""Video manipulation methods for Phase 2."""

from manipulation.frame_freezing import SingleFrameFreezer
from manipulation.region_freezing import RegionFreezer
from manipulation.temporal_looping import TemporalFrameLooper

__all__ = ["TemporalFrameLooper", "SingleFrameFreezer", "RegionFreezer"]
