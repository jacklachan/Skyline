"""
SKY-LINE — MAVLink Interface
Low-level pymavlink communication with SpeedyBee F405 (ArduPilot GUIDED mode).
Handles connection, telemetry reads, and command sends.
"""

import threading
import time
from typing import Any, Dict, Optional

from pymavlink import mavutil


class MAVLinkInterface:
    """Thread-safe MAVLink communication layer for ArduPilot in GUIDED mode."""

    def __init__(self, config: dict, logger=None):
        mc = config.get("mavlink", {})
        self.port = mc.get("serial_port", "/dev/ttyTHS1")
        self.baud = mc.get("baud_rate", 921600)
        self.src_sys = mc.get("source_system", 1)
        self.src_comp = mc.get("source_component", 191)
        self.hb_interval = mc.get("heartbeat_interval_s", 1.0)
        self.cmd_rate = mc.get("command_rate_hz", 10)
        self.ack_timeout = mc.get("ack_timeout_s", 3.0)
        self.ack_retries = mc.get("ack_retries", 3)
        self.log = logger
        self.conn = None
        self._telemetry: Dict[str, Any] = {}
        self._telem_lock = threading.Lock()
        self._running = False
        self._reader_thread: Optional[threading.Thread] = None
        self._hb_thread: Optional[threading.Thread] = None
        self._last_hb_recv = 0.0

    # ---- Connection ----

    def connect(self, timeout_s: float = 10.0) -> bool:
        """Establish MAVLink connection and wait for first heartbeat."""
        try:
            self.conn = mavutil.mavlink_connection(
                self.port, baud=self.baud,
                source_system=self.src_sys,
                source_component=self.src_comp,
            )
            self._log_info(f"Connecting to {self.port} @ {self.baud}...")
            hb = self.conn.wait_heartbeat(timeout=timeout_s)
            if hb is None:
                self._log_info("No heartbeat received — timeout.")
                return False
            self._last_hb_recv = time.time()
            self._log_info(f"Heartbeat from system {self.conn.target_system} "
                           f"component {self.conn.target_component}")
            # Request data streams
            self.conn.mav.request_data_stream_send(
                self.conn.target_system, self.conn.target_component,
                mavutil.mavlink.MAV_DATA_STREAM_ALL, 10, 1)
            self._running = True
            self._reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
            self._reader_thread.start()
            self._hb_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
            self._hb_thread.start()
            return True
        except Exception as e:
            self._log_info(f"Connection failed: {e}")
            return False

    def disconnect(self):
        self._running = False
        if self.conn:
            self.conn.close()

    # ---- Telemetry ----

    def read_telemetry(self) -> Dict[str, Any]:
        """Return a snapshot of the latest telemetry data."""
        with self._telem_lock:
            return dict(self._telemetry)

    @property
    def last_heartbeat_age(self) -> float:
        return time.time() - self._last_hb_recv

    # ---- Mode & Arming ----

    def set_mode_guided(self) -> bool:
        mode_id = self.conn.mode_mapping().get("GUIDED")
        if mode_id is None:
            mode_id = 4  # ArduCopter GUIDED
        self.conn.mav.set_mode_send(
            self.conn.target_system,
            mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
            mode_id)
        return self._wait_ack(mavutil.mavlink.MAV_CMD_DO_SET_MODE)

    def arm(self) -> bool:
        self.conn.mav.command_long_send(
            self.conn.target_system, self.conn.target_component,
            mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
            0, 1, 0, 0, 0, 0, 0, 0)
        return self._wait_ack(mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM)

    def disarm(self) -> bool:
        self.conn.mav.command_long_send(
            self.conn.target_system, self.conn.target_component,
            mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM,
            0, 0, 0, 0, 0, 0, 0, 0)
        return self._wait_ack(mavutil.mavlink.MAV_CMD_COMPONENT_ARM_DISARM)

    def takeoff(self, altitude_m: float) -> bool:
        self.conn.mav.command_long_send(
            self.conn.target_system, self.conn.target_component,
            mavutil.mavlink.MAV_CMD_NAV_TAKEOFF,
            0, 0, 0, 0, 0, 0, 0, altitude_m)
        return self._wait_ack(mavutil.mavlink.MAV_CMD_NAV_TAKEOFF)

    def land(self) -> bool:
        self.conn.mav.command_long_send(
            self.conn.target_system, self.conn.target_component,
            mavutil.mavlink.MAV_CMD_NAV_LAND,
            0, 0, 0, 0, 0, 0, 0, 0)
        return self._wait_ack(mavutil.mavlink.MAV_CMD_NAV_LAND)

    def set_mode_rtl(self) -> bool:
        mode_id = self.conn.mode_mapping().get("RTL", 6)
        self.conn.mav.set_mode_send(
            self.conn.target_system,
            mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
            mode_id)
        return True

    # ---- Navigation Commands ----

    def send_waypoint_global(self, lat: float, lon: float, alt: float):
        """Send SET_POSITION_TARGET_GLOBAL_INT for waypoint cruise."""
        # type_mask: use position only, ignore velocity & acceleration
        type_mask = (0b0000_1111_1111_1000)  # pos only
        self.conn.mav.set_position_target_global_int_send(
            0,  # time_boot_ms
            self.conn.target_system, self.conn.target_component,
            mavutil.mavlink.MAV_FRAME_GLOBAL_RELATIVE_ALT_INT,
            type_mask,
            int(lat * 1e7), int(lon * 1e7), alt,
            0, 0, 0,  # vx vy vz
            0, 0, 0,  # afx afy afz
            0, 0)     # yaw, yaw_rate

    def send_velocity_body(self, vx: float, vy: float, vz: float,
                           yaw_rate: float = 0.0):
        """
        Send SET_POSITION_TARGET_LOCAL_NED with body-frame velocity.
        vx = forward, vy = right, vz = down (NED convention).
        """
        type_mask = (0b0000_0100_0111_0111)  # velocity + yaw_rate only
        # Ignore position (bits 0,1,2), accel (bits 6,7,8), yaw (bit 10)
        # Use velocity (bits 3,4,5 = 0) and yaw_rate (bit 11 = 0)
        type_mask = 0b0000_0101_1100_0111
        self.conn.mav.set_position_target_local_ned_send(
            0,
            self.conn.target_system, self.conn.target_component,
            mavutil.mavlink.MAV_FRAME_BODY_OFFSET_NED,
            type_mask,
            0, 0, 0,         # x y z (ignored)
            vx, vy, vz,      # vx vy vz
            0, 0, 0,         # afx afy afz (ignored)
            0, yaw_rate)     # yaw (ignored), yaw_rate

    def send_hold(self):
        """Send zero velocity to hold position."""
        self.send_velocity_body(0, 0, 0, 0)

    def send_climb(self, rate: float = 1.0):
        """Climb at given rate (NED: negative vz = up)."""
        self.send_velocity_body(0, 0, -abs(rate), 0)

    def set_servo(self, servo_num: int, pwm: int):
        """Actuate a servo for payload release."""
        self.conn.mav.command_long_send(
            self.conn.target_system, self.conn.target_component,
            mavutil.mavlink.MAV_CMD_DO_SET_SERVO,
            0, servo_num, pwm, 0, 0, 0, 0, 0)

    # ---- Internal ----

    def _reader_loop(self):
        """Background thread: continuously read MAVLink messages."""
        while self._running:
            try:
                msg = self.conn.recv_match(blocking=True, timeout=0.5)
                if msg is None:
                    continue
                mtype = msg.get_type()
                with self._telem_lock:
                    if mtype == "HEARTBEAT":
                        self._last_hb_recv = time.time()
                    elif mtype == "GLOBAL_POSITION_INT":
                        self._telemetry["lat"] = msg.lat / 1e7
                        self._telemetry["lon"] = msg.lon / 1e7
                        self._telemetry["alt"] = msg.alt / 1000.0
                        self._telemetry["relative_alt"] = msg.relative_alt / 1000.0
                        self._telemetry["heading"] = msg.hdg / 100.0
                    elif mtype == "SYS_STATUS":
                        self._telemetry["battery_voltage"] = msg.voltage_battery / 1000.0
                        self._telemetry["battery_pct"] = msg.battery_remaining
                    elif mtype == "GPS_RAW_INT":
                        self._telemetry["gps_fix"] = msg.fix_type
                        self._telemetry["satellites"] = msg.satellites_visible
                    elif mtype == "RC_CHANNELS":
                        self._telemetry["rc_channels"] = {
                            f"ch{i}": getattr(msg, f"chan{i}_raw", 0)
                            for i in range(1, 19)
                        }
                    elif mtype == "ATTITUDE":
                        self._telemetry["roll"] = msg.roll
                        self._telemetry["pitch"] = msg.pitch
                        self._telemetry["yaw"] = msg.yaw
            except Exception:
                pass

    def _heartbeat_loop(self):
        """Background thread: send heartbeats at regular intervals."""
        while self._running:
            if self.conn:
                self.conn.mav.heartbeat_send(
                    mavutil.mavlink.MAV_TYPE_ONBOARD_CONTROLLER,
                    mavutil.mavlink.MAV_AUTOPILOT_INVALID,
                    0, 0, 0)
            time.sleep(self.hb_interval)

    def _wait_ack(self, command_id: int) -> bool:
        ack = self.conn.recv_match(type="COMMAND_ACK", blocking=True,
                                   timeout=self.ack_timeout)
        if ack and ack.command == command_id:
            return ack.result == mavutil.mavlink.MAV_RESULT_ACCEPTED
        return False

    def _log_info(self, msg: str):
        if self.log:
            self.log.info(msg)
        else:
            print(f"[MAVLink] {msg}")
