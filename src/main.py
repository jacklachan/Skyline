"""
SKY-LINE — Main Entry Point
Boots all modules, injects dependencies, and runs the mission.
"""

import signal
import sys
from pathlib import Path

import yaml

from .avoidance_planner import AvoidancePlanner
from .landing_detector import LandingDetector
from .logger import FlightLogger
from .mavlink_interface import MAVLinkInterface
from .mission_manager import MissionManager
from .navigation import NavigationEngine
from .perception import PerceptionEngine
from .safety_monitor import SafetyMonitor
from .threat_assessor import ThreatAssessor


def load_config(config_path: str = "config/mission_config.yaml") -> dict:
    """Load YAML configuration."""
    p = Path(config_path)
    if not p.exists():
        print(f"Config file not found: {config_path}")
        sys.exit(1)
    with open(p, "r") as f:
        return yaml.safe_load(f)


def main():
    """Boot sequence and mission execution."""
    # 1. Load config
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config/mission_config.yaml"
    config = load_config(config_path)
    print(f"[BOOT] Config loaded from {config_path}")

    # 2. Initialise logger
    logger = FlightLogger(config)
    logger.info("[BOOT] Logger initialised")

    # 3. Initialise MAVLink
    mavlink = MAVLinkInterface(config, logger)
    if not mavlink.connect():
        logger.critical("[BOOT] MAVLink connection failed — aborting")
        sys.exit(1)
    logger.info("[BOOT] MAVLink connected")

    # 4. Initialise perception
    perception = PerceptionEngine(config, logger)
    if not perception.initialise():
        logger.warning("[BOOT] Perception init failed — running without YOLO")
    else:
        logger.info("[BOOT] Perception engine ready")

    # 5. Initialise remaining modules
    threat_assessor = ThreatAssessor(config)
    avoidance = AvoidancePlanner(config)
    navigation = NavigationEngine(config)
    landing = LandingDetector(config, logger)
    safety = SafetyMonitor(config, mavlink, logger)

    # 6. Create mission manager
    mission = MissionManager(
        config=config,
        mavlink=mavlink,
        perception=perception,
        threat_assessor=threat_assessor,
        avoidance=avoidance,
        navigation=navigation,
        landing=landing,
        safety=safety,
        logger=logger,
    )

    # 7. Handle graceful shutdown
    def shutdown_handler(sig, frame):
        logger.info(f"[SHUTDOWN] Signal {sig} received")
        mission.stop()
        mavlink.disarm()
        mavlink.disconnect()
        perception.release()
        logger.close()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown_handler)
    signal.signal(signal.SIGTERM, shutdown_handler)

    # 8. Run mission
    logger.info("[BOOT] All systems go — starting mission")
    try:
        mission.run()
    except Exception as e:
        logger.critical(f"[FATAL] {e}")
    finally:
        mavlink.disarm()
        mavlink.disconnect()
        perception.release()
        logger.close()


if __name__ == "__main__":
    main()
