"""
SKY-LINE — Safety Monitor
Continuous safety checks with priority-ordered failsafe triggers.
Runs every cycle and can force a FAILSAFE state transition.
"""

import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Optional


class SafetyEvent(str, Enum):
    RC_OVERRIDE = "rc_override"
    MAVLINK_TIMEOUT = "mavlink_timeout"
    LOW_BATTERY = "low_battery"
    CRITICAL_BATTERY = "critical_battery"
    GPS_LOST = "gps_lost"
    ALTITUDE_EXCEEDED = "altitude_exceeded"
    GEOFENCE_BREACH = "geofence_breach"
    PERCEPTION_FAILURE = "perception_failure"


@dataclass
class SafetyStatus:
    safe: bool = True
    event: Optional[SafetyEvent] = None
    details: str = ""
    force_rtl: bool = False
    force_land: bool = False


class SafetyMonitor:
    """Priority-ordered safety monitor running every tick."""

    def __init__(self, config: dict, mavlink_interface=None, logger=None):
        sc = config.get("safety", {})
        self.low_battery_pct = sc.get("low_battery_percent", 20)
        self.critical_battery_pct = sc.get("critical_battery_percent", 10)
        self.gps_fix_min = sc.get("gps_fix_minimum", 3)
        self.mav_timeout = sc.get("mavlink_timeout_s", 3.0)
        self.rc_channel = sc.get("rc_override_channel", 5)
        self.rc_threshold = sc.get("rc_override_pwm_threshold", 1700)
        self.max_alt = sc.get("max_altitude_m", 50.0)
        self.geofence_radius = sc.get("geofence_radius_m", 2000.0)

        self.mavlink = mavlink_interface
        self.log = logger
        self._home_lat: Optional[float] = None
        self._home_lon: Optional[float] = None
        self._perception_ok = True

    def set_home(self, lat: float, lon: float):
        self._home_lat = lat
        self._home_lon = lon

    def set_perception_status(self, ok: bool):
        self._perception_ok = ok

    def check(self, telemetry: Dict[str, Any]) -> SafetyStatus:
        """
        Run all safety checks in priority order.
        Returns the first triggered safety event.
        """
        # Priority 1: RC override
        rc = telemetry.get("rc_channels", {})
        ch_key = f"ch{self.rc_channel}"
        if rc.get(ch_key, 0) > self.rc_threshold:
            return SafetyStatus(
                safe=False, event=SafetyEvent.RC_OVERRIDE,
                details=f"RC ch{self.rc_channel} = {rc.get(ch_key)}")

        # Priority 2: MAVLink heartbeat timeout
        if self.mavlink and self.mavlink.last_heartbeat_age > self.mav_timeout:
            return SafetyStatus(
                safe=False, event=SafetyEvent.MAVLINK_TIMEOUT,
                details=f"Heartbeat age: {self.mavlink.last_heartbeat_age:.1f}s",
                force_rtl=True)

        # Priority 3: Critical battery → force land
        batt = telemetry.get("battery_pct", 100)
        if batt is not None and batt <= self.critical_battery_pct:
            return SafetyStatus(
                safe=False, event=SafetyEvent.CRITICAL_BATTERY,
                details=f"Battery: {batt}%", force_land=True)

        # Priority 3b: Low battery → RTL
        if batt is not None and batt <= self.low_battery_pct:
            return SafetyStatus(
                safe=False, event=SafetyEvent.LOW_BATTERY,
                details=f"Battery: {batt}%", force_rtl=True)

        # Priority 4: GPS fix lost
        gps_fix = telemetry.get("gps_fix", 0)
        if gps_fix < self.gps_fix_min:
            return SafetyStatus(
                safe=False, event=SafetyEvent.GPS_LOST,
                details=f"GPS fix: {gps_fix}")

        # Priority 5: Altitude exceeded
        alt = telemetry.get("relative_alt", 0)
        if alt is not None and alt > self.max_alt:
            return SafetyStatus(
                safe=False, event=SafetyEvent.ALTITUDE_EXCEEDED,
                details=f"Alt: {alt:.1f}m > {self.max_alt}m")

        # Priority 6: Geofence check
        if self._home_lat is not None:
            from .navigation import GPSCoord, NavigationEngine
            home = GPSCoord(self._home_lat, self._home_lon)
            curr_lat = telemetry.get("lat", self._home_lat)
            curr_lon = telemetry.get("lon", self._home_lon)
            curr = GPSCoord(curr_lat, curr_lon)
            dist = NavigationEngine.haversine_distance(home, curr)
            if dist > self.geofence_radius:
                return SafetyStatus(
                    safe=False, event=SafetyEvent.GEOFENCE_BREACH,
                    details=f"Distance from home: {dist:.0f}m",
                    force_rtl=True)

        # Priority 7: Perception failure (non-critical)
        if not self._perception_ok:
            return SafetyStatus(
                safe=False, event=SafetyEvent.PERCEPTION_FAILURE,
                details="YOLO inference failed")

        return SafetyStatus(safe=True)
