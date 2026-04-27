"""
SKY-LINE — Landing Detector
Precision landing alignment using YOLO landing_site detections.
Active only during LANDING_SEARCH and LAND states.
"""

import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

from .threat_assessor import Detection


@dataclass
class LandingTarget:
    """Represents a detected landing pad with alignment info."""
    found: bool = False
    pixel_offset_x: float = 0.0   # pixels from frame center (+ = right)
    pixel_offset_y: float = 0.0   # pixels from frame center (+ = down)
    confidence: float = 0.0
    bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)
    aligned: bool = False          # True if offset < threshold


class LandingDetector:
    """Detects and aligns over a landing pad for precision descent."""

    def __init__(self, config: dict, logger=None):
        lc = config.get("landing", {})
        self.align_threshold_px = lc.get("alignment_threshold_px", 30)
        self.descent_step_m = lc.get("descent_step_m", 1.0)
        self.descent_speed = lc.get("descent_speed_mps", 0.5)
        self.search_timeout_s = lc.get("search_timeout_s", 60.0)
        self.loiter_radius_m = lc.get("search_loiter_radius_m", 5.0)

        self.log = logger
        self._search_start: Optional[float] = None
        self._frame_w = 640
        self._frame_h = 480

    def set_frame_size(self, w: int, h: int):
        self._frame_w = w
        self._frame_h = h

    def start_search(self):
        """Mark the beginning of a landing search."""
        self._search_start = time.time()

    def detect(self, landing_detections: List[Detection]) -> LandingTarget:
        """
        Process landing_site detections and return alignment info.
        Picks the highest-confidence detection if multiple exist.
        """
        if not landing_detections:
            return LandingTarget(found=False)

        # Pick best detection
        best = max(landing_detections, key=lambda d: d.confidence)
        x1, y1, x2, y2 = best.bbox
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0

        # Compute offset from frame center
        fcx = self._frame_w / 2.0
        fcy = self._frame_h / 2.0
        off_x = cx - fcx
        off_y = cy - fcy

        aligned = (abs(off_x) < self.align_threshold_px and
                   abs(off_y) < self.align_threshold_px)

        return LandingTarget(
            found=True,
            pixel_offset_x=off_x,
            pixel_offset_y=off_y,
            confidence=best.confidence,
            bbox=best.bbox,
            aligned=aligned,
        )

    def compute_alignment_velocity(self, target: LandingTarget) -> Tuple[float, float, float]:
        """
        Compute body-frame velocity to center over the landing pad.
        Returns (vx_forward, vy_right, vz_down) in m/s.
        """
        if not target.found:
            return 0.0, 0.0, 0.0

        # Proportional control to center the target
        # Pixel offset → velocity (simple P-controller)
        kp = 0.005  # gain: pixels → m/s
        vx = -target.pixel_offset_y * kp   # forward/back
        vy = target.pixel_offset_x * kp    # left/right

        # Descend only if aligned
        vz = self.descent_speed if target.aligned else 0.0

        # Clamp
        vx = max(-1.0, min(1.0, vx))
        vy = max(-1.0, min(1.0, vy))

        return vx, vy, vz

    def search_timed_out(self) -> bool:
        """True if the landing search has exceeded the timeout."""
        if self._search_start is None:
            return False
        return (time.time() - self._search_start) > self.search_timeout_s
