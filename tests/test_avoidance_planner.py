"""Tests for the AvoidancePlanner module."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.threat_assessor import Detection, ScoredThreat
from src.avoidance_planner import AvoidancePlanner, Sector


def make_config():
    return {
        "avoidance": {
            "nominal_speed_mps": 5.0,
            "avoid_speed_factor": 0.4,
            "lateral_avoid_speed_mps": 2.0,
            "climb_rate_mps": 1.5,
            "rejoin_clear_frames": 3,
        },
        "threat": {
            "avoidance_threshold": 0.35,
            "soft_threshold": 0.20,
        },
    }


def make_threat(sector: str, score: float) -> ScoredThreat:
    det = Detection("building", 0.9, (0, 0, 10, 10), track_id=1)
    return ScoredThreat(det, score, 0.95, 0.1, 1.0, 0.9, sector)


def test_clear_path_cruises():
    ap = AvoidancePlanner(make_config())
    cmd, _ = ap.plan([])
    assert cmd.action == "cruise"
    assert cmd.vx == 5.0


def test_center_blocked_avoids_left():
    ap = AvoidancePlanner(make_config())
    threats = [make_threat("center", 0.5)]
    cmd, sectors = ap.plan(threats)
    assert cmd.action in ("avoid_left", "avoid_right")
    assert abs(cmd.vx) < 5.0  # reduced speed


def test_center_blocked_right_clear():
    ap = AvoidancePlanner(make_config())
    threats = [
        make_threat("center", 0.5),
        make_threat("left", 0.5),  # block left
    ]
    cmd, _ = ap.plan(threats)
    assert cmd.action == "avoid_right"


def test_all_blocked_holds():
    ap = AvoidancePlanner(make_config())
    threats = [
        make_threat("center", 0.5),
        make_threat("left", 0.5),
        make_threat("right", 0.5),
        make_threat("upper_left", 0.5),
        make_threat("upper_center", 0.5),
        make_threat("upper_right", 0.5),
    ]
    cmd, _ = ap.plan(threats)
    assert cmd.action == "hold"
    assert cmd.vx == 0.0


def test_soft_threshold_slows():
    ap = AvoidancePlanner(make_config())
    threats = [make_threat("center", 0.25)]  # between soft and hard
    cmd, _ = ap.plan(threats)
    assert cmd.action == "cruise_slow"
    assert cmd.vx < 5.0


def test_rejoin_clear_frames():
    ap = AvoidancePlanner(make_config())
    # Simulate 3 clear frames
    for _ in range(3):
        ap.plan([])
    assert ap.is_path_clear()


def test_rejoin_resets_on_threat():
    ap = AvoidancePlanner(make_config())
    ap.plan([])
    ap.plan([])
    # Threat appears — should reset
    ap.plan([make_threat("center", 0.5)])
    assert not ap.is_path_clear()


def test_climb_when_lateral_blocked():
    ap = AvoidancePlanner(make_config())
    threats = [
        make_threat("center", 0.5),
        make_threat("left", 0.5),
        make_threat("right", 0.5),
    ]
    cmd, _ = ap.plan(threats)
    assert cmd.action == "climb"
    assert cmd.vz < 0  # NED: negative = up


if __name__ == "__main__":
    test_clear_path_cruises()
    test_center_blocked_avoids_left()
    test_center_blocked_right_clear()
    test_all_blocked_holds()
    test_soft_threshold_slows()
    test_rejoin_clear_frames()
    test_rejoin_resets_on_threat()
    test_climb_when_lateral_blocked()
    print("All avoidance planner tests passed [OK]")
