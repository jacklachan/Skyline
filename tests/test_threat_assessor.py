"""Tests for the ThreatAssessor module."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.threat_assessor import Detection, ThreatAssessor


def make_config():
    return {
        "threat": {
            "class_weights": {
                "bird": 0.4, "building": 0.95, "power_line": 1.0,
                "bus": 0.7, "human": 0.8, "landing_site": 0.0,
            },
            "persistence_frames": 5,
            "persistence_decay_frames": 3,
            "bird_persistence_decay_frames": 1,
            "avoidance_threshold": 0.35,
            "soft_threshold": 0.20,
            "center_weight_max": 1.0,
            "center_weight_min": 0.2,
            "growth_rate_window": 5,
        }
    }


def test_empty_detections():
    ta = ThreatAssessor(make_config())
    threats, landing = ta.score_detections([], 640, 480)
    assert threats == []
    assert landing == []


def test_landing_site_separated():
    ta = ThreatAssessor(make_config())
    dets = [
        Detection("building", 0.9, (100, 100, 200, 200), track_id=1),
        Detection("landing_site", 0.8, (300, 300, 400, 400), track_id=2),
    ]
    threats, landing = ta.score_detections(dets, 640, 480)
    assert len(threats) == 1
    assert threats[0].detection.class_name == "building"
    assert len(landing) == 1
    assert landing[0].class_name == "landing_site"


def test_class_weight_ordering():
    ta = ThreatAssessor(make_config())
    dets = [
        Detection("bird", 0.9, (300, 220, 340, 260), track_id=1),
        Detection("power_line", 0.9, (300, 220, 340, 260), track_id=2),
    ]
    threats, _ = ta.score_detections(dets, 640, 480)
    # power_line (weight=1.0) should score higher than bird (0.4)
    assert threats[0].detection.class_name == "power_line"


def test_persistence_ramps():
    ta = ThreatAssessor(make_config())
    det = Detection("building", 0.9, (300, 200, 400, 300), track_id=42)

    # Frame 1: persistence = 1/5 = 0.2
    threats, _ = ta.score_detections([det], 640, 480)
    p1 = threats[0].persistence
    assert 0.19 < p1 < 0.21

    # Frame 5: persistence = 5/5 = 1.0
    for _ in range(4):
        threats, _ = ta.score_detections([det], 640, 480)
    assert threats[0].persistence == 1.0


def test_center_proximity():
    ta = ThreatAssessor(make_config())
    # Center box
    center_det = Detection("building", 0.9, (300, 220, 340, 260), track_id=1)
    # Edge box
    edge_det = Detection("building", 0.9, (0, 0, 40, 40), track_id=2)

    threats, _ = ta.score_detections([center_det, edge_det], 640, 480)
    center_t = [t for t in threats if t.detection.track_id == 1][0]
    edge_t = [t for t in threats if t.detection.track_id == 2][0]
    assert center_t.center_proximity > edge_t.center_proximity


def test_area_ratio():
    ta = ThreatAssessor(make_config())
    # Full frame box
    big = Detection("building", 0.9, (0, 0, 640, 480), track_id=1)
    threats, _ = ta.score_detections([big], 640, 480)
    assert abs(threats[0].area_ratio - 1.0) < 0.01

    # Tiny box
    ta2 = ThreatAssessor(make_config())
    small = Detection("building", 0.9, (0, 0, 10, 10), track_id=1)
    threats2, _ = ta2.score_detections([small], 640, 480)
    assert threats2[0].area_ratio < 0.001


def test_bird_fast_decay():
    ta = ThreatAssessor(make_config())
    det = Detection("bird", 0.9, (300, 200, 340, 260), track_id=99)

    # See it for 3 frames
    for _ in range(3):
        ta.score_detections([det], 640, 480)
    assert 99 in ta._tracks

    # Absent for 1 frame — bird_decay = 1, should be removed
    ta.score_detections([], 640, 480)
    assert 99 not in ta._tracks


def test_sector_assignment():
    ta = ThreatAssessor(make_config())
    # Left sector (x < 640/3 ≈ 213)
    left = Detection("building", 0.9, (50, 300, 100, 400), track_id=1)
    # Center sector
    center = Detection("building", 0.9, (280, 300, 360, 400), track_id=2)
    # Right sector
    right = Detection("building", 0.9, (500, 300, 600, 400), track_id=3)

    threats, _ = ta.score_detections([left, center, right], 640, 480)
    sectors = {t.detection.track_id: t.sector for t in threats}
    assert sectors[1] == "left"
    assert sectors[2] == "center"
    assert sectors[3] == "right"


if __name__ == "__main__":
    test_empty_detections()
    test_landing_site_separated()
    test_class_weight_ordering()
    test_persistence_ramps()
    test_center_proximity()
    test_area_ratio()
    test_bird_fast_decay()
    test_sector_assignment()
    print("All threat assessor tests passed [OK]")
