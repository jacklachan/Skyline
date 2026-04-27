"""
SKY-LINE — Navigation Engine
GPS waypoint management, haversine math, bearing & distance computation,
and path generation between two GPS coordinates.
"""

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

EARTH_RADIUS_M = 6_371_000.0


@dataclass
class GPSCoord:
    lat: float
    lon: float
    alt: float = 0.0

    def as_tuple(self) -> Tuple[float, float]:
        return (self.lat, self.lon)


@dataclass
class NavigationState:
    waypoints: List[GPSCoord] = field(default_factory=list)
    current_wp_index: int = 0
    completed: bool = False

    @property
    def current_waypoint(self) -> Optional[GPSCoord]:
        if self.current_wp_index < len(self.waypoints):
            return self.waypoints[self.current_wp_index]
        return None

    @property
    def total_waypoints(self) -> int:
        return len(self.waypoints)

    @property
    def destination(self) -> Optional[GPSCoord]:
        return self.waypoints[-1] if self.waypoints else None


class NavigationEngine:
    def __init__(self, config: dict):
        m = config.get("mission", {})
        self.waypoint_spacing_m = m.get("waypoint_spacing_m", 100.0)
        self.wp_reach_radius_m = m.get("waypoint_reach_radius_m", 3.0)
        self.landing_proximity_m = m.get("landing_proximity_m", 15.0)
        self.cruise_altitude_m = m.get("cruise_altitude_m", 25.0)
        self.nav_state = NavigationState()

    def generate_path(self, point_a: GPSCoord, point_b: GPSCoord) -> List[GPSCoord]:
        total_dist = self.haversine_distance(point_a, point_b)
        n = max(1, int(math.ceil(total_dist / self.waypoint_spacing_m)))
        wps: List[GPSCoord] = [point_a]
        for i in range(1, n):
            p = self._interpolate(point_a, point_b, i / n)
            p.alt = self.cruise_altitude_m
            wps.append(p)
        wps.append(GPSCoord(point_b.lat, point_b.lon, self.cruise_altitude_m))
        self.nav_state = NavigationState(waypoints=wps)
        return wps

    @staticmethod
    def haversine_distance(a: GPSCoord, b: GPSCoord) -> float:
        la1, lo1 = math.radians(a.lat), math.radians(a.lon)
        la2, lo2 = math.radians(b.lat), math.radians(b.lon)
        dl, do = la2 - la1, lo2 - lo1
        h = math.sin(dl/2)**2 + math.cos(la1)*math.cos(la2)*math.sin(do/2)**2
        return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(h))

    @staticmethod
    def compute_bearing(a: GPSCoord, b: GPSCoord) -> float:
        la1, lo1 = math.radians(a.lat), math.radians(a.lon)
        la2, lo2 = math.radians(b.lat), math.radians(b.lon)
        x = math.sin(lo2-lo1) * math.cos(la2)
        y = math.cos(la1)*math.sin(la2) - math.sin(la1)*math.cos(la2)*math.cos(lo2-lo1)
        return math.degrees(math.atan2(x, y)) % 360.0

    @staticmethod
    def heading_error(current: float, desired: float) -> float:
        return (desired - current + 540) % 360 - 180

    def reached_waypoint(self, pos: GPSCoord) -> bool:
        wp = self.nav_state.current_waypoint
        return wp is not None and self.haversine_distance(pos, wp) <= self.wp_reach_radius_m

    def advance_waypoint(self) -> bool:
        self.nav_state.current_wp_index += 1
        if self.nav_state.current_wp_index >= self.nav_state.total_waypoints:
            self.nav_state.completed = True
            return False
        return True

    def near_destination(self, pos: GPSCoord) -> bool:
        d = self.nav_state.destination
        return d is not None and self.haversine_distance(pos, d) <= self.landing_proximity_m

    def distance_to_current_wp(self, pos: GPSCoord) -> float:
        wp = self.nav_state.current_waypoint
        return self.haversine_distance(pos, wp) if wp else float("inf")

    def bearing_to_current_wp(self, pos: GPSCoord) -> float:
        wp = self.nav_state.current_waypoint
        return self.compute_bearing(pos, wp) if wp else 0.0

    @staticmethod
    def _interpolate(a: GPSCoord, b: GPSCoord, f: float) -> GPSCoord:
        la1, lo1 = math.radians(a.lat), math.radians(a.lon)
        la2, lo2 = math.radians(b.lat), math.radians(b.lon)
        dl, do = la2-la1, lo2-lo1
        h = math.sin(dl/2)**2 + math.cos(la1)*math.cos(la2)*math.sin(do/2)**2
        d = 2*math.asin(math.sqrt(h))
        if d < 1e-12:
            return GPSCoord(a.lat, a.lon)
        A = math.sin((1-f)*d)/math.sin(d)
        B = math.sin(f*d)/math.sin(d)
        x = A*math.cos(la1)*math.cos(lo1) + B*math.cos(la2)*math.cos(lo2)
        y = A*math.cos(la1)*math.sin(lo1) + B*math.cos(la2)*math.sin(lo2)
        z = A*math.sin(la1) + B*math.sin(la2)
        return GPSCoord(math.degrees(math.atan2(z, math.sqrt(x**2+y**2))),
                        math.degrees(math.atan2(y, x)))
