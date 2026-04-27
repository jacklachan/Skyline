"""
SKY-LINE — Structured Flight Logger
Writes JSON-lines (.jsonl) logs for every mission cycle.
Captures GPS, attitude, battery, state transitions, YOLO detections,
threat scores, MAVLink commands, and safety events.
"""

import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


class FlightLogger:
    """Structured JSON-lines logger for flight data and events."""

    def __init__(self, config: dict):
        log_cfg = config.get("logging", {})
        self.log_dir = Path(log_cfg.get("log_dir", "logs/"))
        self.log_level = getattr(logging, log_cfg.get("log_level", "INFO").upper(), logging.INFO)
        self.log_detections = log_cfg.get("log_detections", True)
        self.log_commands = log_cfg.get("log_commands", True)
        self.log_gps = log_cfg.get("log_gps", True)
        self.log_state_transitions = log_cfg.get("log_state_transitions", True)
        self.save_detection_frames = log_cfg.get("save_detection_frames", False)
        self.frame_save_interval = log_cfg.get("frame_save_interval", 30)

        # Create log directory
        self.log_dir.mkdir(parents=True, exist_ok=True)

        # Mission log file
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.mission_log_path = self.log_dir / f"mission_{timestamp}.jsonl"
        self._log_file = open(self.mission_log_path, "a", encoding="utf-8")

        # Frame save directory
        if self.save_detection_frames:
            self.frame_dir = self.log_dir / f"frames_{timestamp}"
            self.frame_dir.mkdir(parents=True, exist_ok=True)

        # Python logger for console output
        self._logger = logging.getLogger("skyline")
        self._logger.setLevel(self.log_level)
        if not self._logger.handlers:
            ch = logging.StreamHandler()
            ch.setLevel(self.log_level)
            fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
            ch.setFormatter(fmt)
            self._logger.addHandler(ch)

            fh = logging.FileHandler(self.log_dir / f"console_{timestamp}.log")
            fh.setLevel(logging.DEBUG)
            fh.setFormatter(fmt)
            self._logger.addHandler(fh)

        self._cycle_count = 0
        self.info(f"Flight logger initialised — writing to {self.mission_log_path}")

    # --- Public API ---

    def log_cycle(
        self,
        telemetry: Optional[Dict[str, Any]] = None,
        detections: Optional[List[Dict[str, Any]]] = None,
        threats: Optional[Dict[str, Any]] = None,
        command: Optional[Dict[str, Any]] = None,
        state: Optional[str] = None,
        extras: Optional[Dict[str, Any]] = None,
    ):
        """Log a full mission cycle (called once per main-loop tick)."""
        self._cycle_count += 1
        record: Dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "cycle": self._cycle_count,
        }

        if state is not None:
            record["state"] = state

        if self.log_gps and telemetry:
            record["telemetry"] = {
                "lat": telemetry.get("lat"),
                "lon": telemetry.get("lon"),
                "alt": telemetry.get("alt"),
                "relative_alt": telemetry.get("relative_alt"),
                "heading": telemetry.get("heading"),
                "battery_pct": telemetry.get("battery_pct"),
                "battery_voltage": telemetry.get("battery_voltage"),
                "gps_fix": telemetry.get("gps_fix"),
                "satellites": telemetry.get("satellites"),
            }

        if self.log_detections and detections:
            record["detections"] = detections

        if threats:
            record["threats"] = threats

        if self.log_commands and command:
            record["command"] = command

        if extras:
            record["extras"] = extras

        self._write_record(record)

    def log_state_transition(self, from_state: str, to_state: str, reason: str = ""):
        """Log a state machine transition."""
        if not self.log_state_transitions:
            return
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": "state_transition",
            "from": from_state,
            "to": to_state,
            "reason": reason,
        }
        self._write_record(record)
        self.info(f"State: {from_state} → {to_state} ({reason})")

    def log_safety_event(self, event_type: str, details: str):
        """Log a safety / failsafe event."""
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": "safety",
            "type": event_type,
            "details": details,
        }
        self._write_record(record)
        self.warning(f"SAFETY [{event_type}]: {details}")

    def log_command_sent(self, command_type: str, params: Dict[str, Any]):
        """Log a MAVLink command that was sent."""
        if not self.log_commands:
            return
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": "command_sent",
            "type": command_type,
            "params": params,
        }
        self._write_record(record)

    def save_frame(self, frame, detections: Optional[list] = None):
        """Save a detection-annotated frame to disk (if enabled)."""
        if not self.save_detection_frames:
            return
        if self._cycle_count % self.frame_save_interval != 0:
            return
        try:
            import cv2
            filename = self.frame_dir / f"frame_{self._cycle_count:06d}.jpg"
            cv2.imwrite(str(filename), frame)
        except Exception as e:
            self.debug(f"Frame save failed: {e}")

    # --- Convenience wrappers for Python logging ---

    def debug(self, msg: str):
        self._logger.debug(msg)

    def info(self, msg: str):
        self._logger.info(msg)

    def warning(self, msg: str):
        self._logger.warning(msg)

    def error(self, msg: str):
        self._logger.error(msg)

    def critical(self, msg: str):
        self._logger.critical(msg)

    # --- Internal ---

    def _write_record(self, record: dict):
        """Write a single JSON record to the log file."""
        try:
            self._log_file.write(json.dumps(record, default=str) + "\n")
            self._log_file.flush()
        except Exception as e:
            self._logger.error(f"Log write failed: {e}")

    def close(self):
        """Flush and close the log file."""
        if self._log_file and not self._log_file.closed:
            self._log_file.flush()
            self._log_file.close()
        self.info("Flight logger closed.")

    def __del__(self):
        self.close()
