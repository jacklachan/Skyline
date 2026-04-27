"""
SKY-LINE — Mission Manager (State Machine)
9-state machine orchestrating the full autonomous delivery mission.
States: PREFLIGHT, TAKEOFF, CRUISE, AVOID, REJOIN, LANDING_SEARCH, LAND, DROP_PAYLOAD, FAILSAFE
"""

import time
from enum import Enum
from typing import Optional

from .avoidance_planner import AvoidancePlanner
from .landing_detector import LandingDetector
from .logger import FlightLogger
from .mavlink_interface import MAVLinkInterface
from .navigation import GPSCoord, NavigationEngine
from .perception import PerceptionEngine
from .safety_monitor import SafetyEvent, SafetyMonitor
from .threat_assessor import ThreatAssessor


class State(str, Enum):
    PREFLIGHT = "PREFLIGHT"
    TAKEOFF = "TAKEOFF"
    CRUISE = "CRUISE"
    AVOID = "AVOID"
    REJOIN = "REJOIN"
    LANDING_SEARCH = "LANDING_SEARCH"
    LAND = "LAND"
    DROP_PAYLOAD = "DROP_PAYLOAD"
    FAILSAFE = "FAILSAFE"


class MissionManager:
    """Central orchestrator — runs the main loop and state machine."""

    def __init__(self, config: dict,
                 mavlink: MAVLinkInterface,
                 perception: PerceptionEngine,
                 threat_assessor: ThreatAssessor,
                 avoidance: AvoidancePlanner,
                 navigation: NavigationEngine,
                 landing: LandingDetector,
                 safety: SafetyMonitor,
                 logger: FlightLogger):
        self.config = config
        self.mav = mavlink
        self.perception = perception
        self.threat = threat_assessor
        self.avoidance = avoidance
        self.nav = navigation
        self.landing = landing
        self.safety = safety
        self.log = logger

        mc = config.get("mission", {})
        self.cruise_alt = mc.get("cruise_altitude_m", 25.0)
        self.takeoff_alt = mc.get("takeoff_complete_alt_m", 20.0)
        self.max_mission_time = mc.get("max_mission_time_s", 600)

        self.state = State.PREFLIGHT
        self._mission_active = True
        self._mission_start: Optional[float] = None
        self._loop_rate = config.get("mavlink", {}).get("command_rate_hz", 10)

    # ---- Main Loop ----

    def run(self):
        """Main mission loop — runs at configured rate until mission ends."""
        self._mission_start = time.time()
        self.log.info("=== SKY-LINE Mission Started ===")
        period = 1.0 / self._loop_rate

        while self._mission_active:
            t0 = time.time()
            try:
                self._tick()
            except Exception as e:
                self.log.error(f"Tick error: {e}")

            elapsed = time.time() - t0
            sleep_time = period - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

        self.log.info("=== SKY-LINE Mission Ended ===")

    def stop(self):
        self._mission_active = False

    # ---- Core Tick ----

    def _tick(self):
        """Single cycle of the state machine."""
        # 1. Read telemetry
        telemetry = self.mav.read_telemetry()

        # 2. Safety check (can force FAILSAFE from any state)
        safety_status = self.safety.check(telemetry)
        if not safety_status.safe and self.state != State.FAILSAFE:
            if safety_status.event == SafetyEvent.RC_OVERRIDE:
                self.log.log_safety_event("RC_OVERRIDE", safety_status.details)
                # Don't transition — pilot has control
                return
            self._transition(State.FAILSAFE, safety_status.details)
            self._handle_failsafe(safety_status)
            return

        # 3. Mission timeout
        if (self._mission_start and
                time.time() - self._mission_start > self.max_mission_time):
            self._transition(State.FAILSAFE, "Mission timeout")
            self.mav.set_mode_rtl()
            return

        # 4. Perception
        frame, detections = self.perception.get_frame_and_detections()
        fw = self.perception.frame_w
        fh = self.perception.frame_h

        if frame is not None:
            self.safety.set_perception_status(True)
        else:
            self.safety.set_perception_status(False)

        # 5. Threat assessment
        threats, landing_dets = self.threat.score_detections(detections, fw, fh)

        # 6. State-specific logic
        current_pos = GPSCoord(
            telemetry.get("lat", 0), telemetry.get("lon", 0),
            telemetry.get("relative_alt", 0))

        if self.state == State.PREFLIGHT:
            self._do_preflight(telemetry)
        elif self.state == State.TAKEOFF:
            self._do_takeoff(telemetry)
        elif self.state == State.CRUISE:
            self._do_cruise(telemetry, current_pos, threats)
        elif self.state == State.AVOID:
            self._do_avoid(telemetry, threats)
        elif self.state == State.REJOIN:
            self._do_rejoin(telemetry, current_pos, threats)
        elif self.state == State.LANDING_SEARCH:
            self._do_landing_search(telemetry, landing_dets)
        elif self.state == State.LAND:
            self._do_land(telemetry, landing_dets)
        elif self.state == State.DROP_PAYLOAD:
            self._do_drop_payload()
        elif self.state == State.FAILSAFE:
            pass  # Handled above

        # 7. Logging
        threat_info = {
            "count": len(threats),
            "top_score": threats[0].score if threats else 0.0,
        }
        det_info = [{"class": d.class_name, "conf": d.confidence}
                    for d in detections[:5]]
        self.log.log_cycle(
            telemetry=telemetry, detections=det_info,
            threats=threat_info, state=self.state.value)

        if frame is not None:
            self.log.save_frame(frame, detections)

    # ---- State Handlers ----

    def _do_preflight(self, telemetry):
        gps_fix = telemetry.get("gps_fix", 0)
        batt = telemetry.get("battery_pct", 0)

        checks = {
            "GPS fix": gps_fix >= 3,
            "Battery": batt is not None and batt > 30,
            "MAVLink": self.mav.last_heartbeat_age < 2.0,
            "Perception": self.perception.model is not None,
        }

        all_ok = all(checks.values())
        for name, ok in checks.items():
            status = "✓" if ok else "✗"
            self.log.info(f"  Preflight {name}: {status}")

        if all_ok:
            # Generate path
            mc = self.config.get("mission", {})
            a = GPSCoord(mc["point_a"]["lat"], mc["point_a"]["lon"])
            b = GPSCoord(mc["point_b"]["lat"], mc["point_b"]["lon"])
            wps = self.nav.generate_path(a, b)
            self.log.info(f"Path generated: {len(wps)} waypoints")

            # Set home for geofence
            self.safety.set_home(a.lat, a.lon)

            self._transition(State.TAKEOFF, "Preflight passed")

    def _do_takeoff(self, telemetry):
        alt = telemetry.get("relative_alt", 0)
        if alt < 1.0:
            # Not yet armed / taking off
            self.mav.set_mode_guided()
            self.mav.arm()
            self.mav.takeoff(self.cruise_alt)
            self.log.info(f"Takeoff commanded to {self.cruise_alt}m")
        elif alt >= self.takeoff_alt:
            self._transition(State.CRUISE, f"Altitude {alt:.1f}m reached")

    def _do_cruise(self, telemetry, current_pos, threats):
        # Check if near destination
        if self.nav.near_destination(current_pos):
            self._transition(State.LANDING_SEARCH, "Near destination")
            self.landing.start_search()
            return

        # Check threats in center
        cmd, sectors = self.avoidance.plan(threats)
        if cmd.action not in ("cruise", "cruise_slow"):
            self.avoidance.reset_clear_count()
            self._transition(State.AVOID, f"Obstacle: {cmd.action}")
            return

        # Navigate to waypoint
        if self.nav.reached_waypoint(current_pos):
            if not self.nav.advance_waypoint():
                self._transition(State.LANDING_SEARCH, "All waypoints reached")
                self.landing.start_search()
                return
            self.log.info(f"Waypoint {self.nav.nav_state.current_wp_index} reached")

        wp = self.nav.nav_state.current_waypoint
        if wp:
            self.mav.send_waypoint_global(wp.lat, wp.lon, wp.alt)

    def _do_avoid(self, telemetry, threats):
        cmd, sectors = self.avoidance.plan(threats)

        if cmd.action == "hold":
            self.mav.send_hold()
            self.mav.send_climb(0.5)
            self.log.debug("AVOID: holding — no safe sector")
        else:
            self.mav.send_velocity_body(cmd.vx, cmd.vy, cmd.vz, cmd.yaw_rate)
            self.log.debug(f"AVOID: {cmd.action} vx={cmd.vx:.1f} vy={cmd.vy:.1f}")

        if self.avoidance.is_path_clear():
            self._transition(State.REJOIN, "Path clear")

    def _do_rejoin(self, telemetry, current_pos, threats):
        # Check for new threats
        cmd, _ = self.avoidance.plan(threats)
        if cmd.action not in ("cruise", "cruise_slow"):
            self.avoidance.reset_clear_count()
            self._transition(State.AVOID, "New threat during rejoin")
            return

        # Navigate back to waypoint
        wp = self.nav.nav_state.current_waypoint
        if wp:
            self.mav.send_waypoint_global(wp.lat, wp.lon, wp.alt)

        if self.nav.reached_waypoint(current_pos):
            self.nav.advance_waypoint()
            self._transition(State.CRUISE, "Waypoint reached after rejoin")

    def _do_landing_search(self, telemetry, landing_dets):
        if self.landing.search_timed_out():
            self._transition(State.FAILSAFE, "Landing search timeout")
            self.mav.set_mode_rtl()
            return

        self.landing.set_frame_size(self.perception.frame_w,
                                     self.perception.frame_h)
        target = self.landing.detect(landing_dets)

        if target.found and target.aligned:
            self._transition(State.LAND, "Landing target aligned")
        elif target.found:
            vx, vy, vz = self.landing.compute_alignment_velocity(target)
            self.mav.send_velocity_body(vx, vy, vz)
            self.log.debug(f"Aligning: offset=({target.pixel_offset_x:.0f},"
                           f"{target.pixel_offset_y:.0f})")
        else:
            # Loiter and search
            self.mav.send_hold()

    def _do_land(self, telemetry, landing_dets):
        alt = telemetry.get("relative_alt", 0)
        if alt is not None and alt < 0.5:
            self._transition(State.DROP_PAYLOAD, "Touchdown")
            return

        # Continue alignment during descent
        self.landing.set_frame_size(self.perception.frame_w,
                                     self.perception.frame_h)
        target = self.landing.detect(landing_dets)
        if target.found:
            vx, vy, vz = self.landing.compute_alignment_velocity(target)
            self.mav.send_velocity_body(vx, vy, vz)
        else:
            self.mav.land()

    def _do_drop_payload(self):
        self.log.info("Dropping payload...")
        self.mav.set_servo(9, 1900)  # Open servo
        time.sleep(2.0)
        self.mav.set_servo(9, 1100)  # Close servo
        self.log.info("Payload delivered. Mission complete.")
        self._mission_active = False

    def _handle_failsafe(self, status):
        self.log.log_safety_event(status.event.value, status.details)
        if status.force_land:
            self.mav.land()
        elif status.force_rtl:
            self.mav.set_mode_rtl()
        else:
            self.mav.send_hold()

    def _transition(self, new_state: State, reason: str = ""):
        old = self.state
        self.state = new_state
        self.log.log_state_transition(old.value, new_state.value, reason)
