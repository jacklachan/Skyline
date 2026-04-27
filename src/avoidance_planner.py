"""
SKY-LINE — Avoidance Planner
Sector-based reactive obstacle avoidance.
Divides the camera frame into sectors, accumulates per-sector threat,
and generates body-frame velocity commands to dodge obstacles.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple

from .threat_assessor import ScoredThreat


class Sector(str, Enum):
    UPPER_LEFT = "upper_left"
    UPPER_CENTER = "upper_center"
    UPPER_RIGHT = "upper_right"
    LEFT = "left"
    CENTER = "center"
    RIGHT = "right"


@dataclass
class AvoidanceCommand:
    """Velocity command in body frame (NED: vx=forward, vy=right, vz=down)."""
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    yaw_rate: float = 0.0
    action: str = "none"  # "cruise", "avoid_left", "avoid_right", "climb", "hold"


class AvoidancePlanner:
    """Generates avoidance manoeuvres based on sector threat analysis."""

    def __init__(self, config: dict):
        ac = config.get("avoidance", {})
        tc = config.get("threat", {})

        self.nominal_speed = ac.get("nominal_speed_mps", 5.0)
        self.avoid_factor = ac.get("avoid_speed_factor", 0.4)
        self.lateral_speed = ac.get("lateral_avoid_speed_mps", 2.0)
        self.climb_rate = ac.get("climb_rate_mps", 1.5)
        self.rejoin_clear_frames = ac.get("rejoin_clear_frames", 8)

        self.avoidance_threshold = tc.get("avoidance_threshold", 0.35)
        self.soft_threshold = tc.get("soft_threshold", 0.20)

        self._center_clear_count = 0

    def analyse_sectors(self, threats: List[ScoredThreat]) -> Dict[str, float]:
        """Accumulate threat scores per sector."""
        sector_scores: Dict[str, float] = {s.value: 0.0 for s in Sector}
        for t in threats:
            sec = t.sector
            if sec in sector_scores:
                sector_scores[sec] += t.score
        return sector_scores

    def plan(self, threats: List[ScoredThreat],
             bearing: float = 0.0) -> Tuple[AvoidanceCommand, Dict[str, float]]:
        """
        Given scored threats, decide avoidance action.
        Returns (command, sector_scores).
        """
        sectors = self.analyse_sectors(threats)
        center_threat = sectors.get(Sector.CENTER.value, 0.0)

        # Track how many consecutive frames center is clear
        if center_threat < self.avoidance_threshold:
            self._center_clear_count += 1
        else:
            self._center_clear_count = 0

        # --- Decision logic ---
        if center_threat < self.soft_threshold:
            # Fully clear — cruise
            return AvoidanceCommand(
                vx=self.nominal_speed, action="cruise"), sectors

        if center_threat < self.avoidance_threshold:
            # Soft zone — reduce speed but continue
            return AvoidanceCommand(
                vx=self.nominal_speed * self.avoid_factor, action="cruise_slow"), sectors

        # Center is blocked — find safest lateral sector
        lateral = {
            Sector.LEFT.value: sectors.get(Sector.LEFT.value, 0.0),
            Sector.RIGHT.value: sectors.get(Sector.RIGHT.value, 0.0),
        }
        upper = {
            Sector.UPPER_LEFT.value: sectors.get(Sector.UPPER_LEFT.value, 0.0),
            Sector.UPPER_CENTER.value: sectors.get(Sector.UPPER_CENTER.value, 0.0),
            Sector.UPPER_RIGHT.value: sectors.get(Sector.UPPER_RIGHT.value, 0.0),
        }

        best_lat = min(lateral, key=lateral.get)
        best_up = min(upper, key=upper.get)

        # Check if any lateral is safe
        if lateral[best_lat] < self.avoidance_threshold:
            if best_lat == Sector.LEFT.value:
                return AvoidanceCommand(
                    vx=self.nominal_speed * self.avoid_factor,
                    vy=-self.lateral_speed,
                    yaw_rate=-15.0,
                    action="avoid_left"), sectors
            else:
                return AvoidanceCommand(
                    vx=self.nominal_speed * self.avoid_factor,
                    vy=self.lateral_speed,
                    yaw_rate=15.0,
                    action="avoid_right"), sectors

        # Lateral blocked — try climbing
        if upper[best_up] < self.avoidance_threshold:
            return AvoidanceCommand(
                vx=self.nominal_speed * self.avoid_factor,
                vz=-self.climb_rate,  # NED: negative = up
                action="climb"), sectors

        # No safe sector — hold position
        return AvoidanceCommand(
            vx=0.0, vy=0.0, vz=-self.climb_rate * 0.5,
            action="hold"), sectors

    def is_path_clear(self) -> bool:
        """True if center has been clear for rejoin_clear_frames."""
        return self._center_clear_count >= self.rejoin_clear_frames

    def reset_clear_count(self):
        self._center_clear_count = 0

    def center_clear_frames(self) -> int:
        return self._center_clear_count
