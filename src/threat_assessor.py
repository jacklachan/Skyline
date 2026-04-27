"""
SKY-LINE — Threat Assessor
Multi-factor threat scoring with temporal persistence tracking.
Score = W_class × Confidence × AreaRatio × Persistence × CenterProximity
"""

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


@dataclass
class Detection:
    """A single YOLO detection."""
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    track_id: Optional[int] = None


@dataclass
class TrackedObject:
    """Persistence tracker for a single detected object."""
    class_name: str
    frames_seen: int = 1
    frames_absent: int = 0
    last_area_ratio: float = 0.0
    area_history: List[float] = field(default_factory=list)
    last_seen: float = field(default_factory=time.time)


@dataclass
class ScoredThreat:
    """A detection with its computed threat score."""
    detection: Detection
    score: float
    class_weight: float
    area_ratio: float
    persistence: float
    center_proximity: float
    sector: str  # which image sector this falls in


class ThreatAssessor:
    """Scores YOLO detections using multi-factor threat model."""

    def __init__(self, config: dict):
        tc = config.get("threat", {})
        self.class_weights: Dict[str, float] = tc.get("class_weights", {
            "bird": 0.4, "building": 0.95, "power_line": 1.0,
            "bus": 0.7, "human": 0.8, "landing_site": 0.0,
        })
        self.persistence_frames = tc.get("persistence_frames", 5)
        self.decay_frames = tc.get("persistence_decay_frames", 3)
        self.bird_decay = tc.get("bird_persistence_decay_frames", 1)
        self.avoidance_threshold = tc.get("avoidance_threshold", 0.35)
        self.soft_threshold = tc.get("soft_threshold", 0.20)
        self.center_max = tc.get("center_weight_max", 1.0)
        self.center_min = tc.get("center_weight_min", 0.2)
        self.growth_window = tc.get("growth_rate_window", 5)

        # Persistence state
        self._tracks: Dict[int, TrackedObject] = {}
        self._next_id = 0

    def score_detections(
        self,
        detections: List[Detection],
        frame_w: int,
        frame_h: int,
    ) -> Tuple[List[ScoredThreat], List[Detection]]:
        """
        Score all detections. Returns:
          - list of ScoredThreat (obstacles only, sorted by score desc)
          - list of Detection for landing_site class (forwarded separately)
        """
        obstacles: List[ScoredThreat] = []
        landing_targets: List[Detection] = []

        seen_ids = set()

        for det in detections:
            # Separate landing site
            if det.class_name == "landing_site":
                landing_targets.append(det)
                continue

            # Assign track ID if missing (fallback: use auto-increment)
            if det.track_id is None:
                det.track_id = self._next_id
                self._next_id += 1

            tid = det.track_id
            seen_ids.add(tid)

            # Update persistence
            if tid in self._tracks:
                self._tracks[tid].frames_seen += 1
                self._tracks[tid].frames_absent = 0
            else:
                self._tracks[tid] = TrackedObject(class_name=det.class_name)

            track = self._tracks[tid]

            # --- Compute factors ---
            w_class = self.class_weights.get(det.class_name, 0.5)
            confidence = det.confidence
            area_ratio = self._area_ratio(det.bbox, frame_w, frame_h)
            persistence = min(track.frames_seen / self.persistence_frames, 1.0)
            center_prox = self._center_proximity(det.bbox, frame_w, frame_h)
            sector = self._assign_sector(det.bbox, frame_w, frame_h)

            # Track area history for growth rate
            track.area_history.append(area_ratio)
            if len(track.area_history) > self.growth_window:
                track.area_history.pop(0)
            track.last_area_ratio = area_ratio

            score = w_class * confidence * area_ratio * persistence * center_prox

            obstacles.append(ScoredThreat(
                detection=det, score=score, class_weight=w_class,
                area_ratio=area_ratio, persistence=persistence,
                center_proximity=center_prox, sector=sector,
            ))

        # Decay absent tracks
        absent_ids = set(self._tracks.keys()) - seen_ids
        to_remove = []
        for tid in absent_ids:
            t = self._tracks[tid]
            decay_limit = self.bird_decay if t.class_name == "bird" else self.decay_frames
            t.frames_absent += 1
            if t.frames_absent >= decay_limit:
                to_remove.append(tid)
        for tid in to_remove:
            del self._tracks[tid]

        obstacles.sort(key=lambda x: x.score, reverse=True)
        return obstacles, landing_targets

    def get_growth_rate(self, track_id: int) -> float:
        """Return ΔA/Δt for a tracked object (positive = approaching)."""
        t = self._tracks.get(track_id)
        if t is None or len(t.area_history) < 2:
            return 0.0
        return t.area_history[-1] - t.area_history[0]

    def reset(self):
        self._tracks.clear()

    # ---- Internal ----

    @staticmethod
    def _area_ratio(bbox: Tuple[int, int, int, int], fw: int, fh: int) -> float:
        x1, y1, x2, y2 = bbox
        box_area = max(0, x2 - x1) * max(0, y2 - y1)
        frame_area = fw * fh
        return box_area / frame_area if frame_area > 0 else 0.0

    def _center_proximity(self, bbox: Tuple[int, int, int, int],
                          fw: int, fh: int) -> float:
        x1, y1, x2, y2 = bbox
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        fcx, fcy = fw / 2.0, fh / 2.0
        max_dist = (fcx**2 + fcy**2) ** 0.5
        dist = ((cx - fcx)**2 + (cy - fcy)**2) ** 0.5
        ratio = 1.0 - (dist / max_dist) if max_dist > 0 else 1.0
        return self.center_min + ratio * (self.center_max - self.center_min)

    @staticmethod
    def _assign_sector(bbox: Tuple[int, int, int, int],
                       fw: int, fh: int) -> str:
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        col_third = fw / 3.0
        row_half = fh / 2.0
        if cy < row_half:
            row = "upper_"
        else:
            row = ""
        if cx < col_third:
            col = "left"
        elif cx < 2 * col_third:
            col = "center"
        else:
            col = "right"
        return row + col
