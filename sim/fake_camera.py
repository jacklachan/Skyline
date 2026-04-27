"""
SKY-LINE — Fake Camera (Simulation)
Generates synthetic camera frames with configurable obstacle detections
for SITL testing without a real camera.
"""

import random
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from src.threat_assessor import Detection


class FakeCamera:
    """
    Simulates a camera feed with synthetic obstacle detections.
    Use this for SITL testing when no physical camera is available.
    """

    COLORS = {
        "bird": (50, 200, 255),
        "building": (100, 100, 200),
        "power_line": (0, 0, 255),
        "bus": (255, 150, 0),
        "human": (0, 255, 0),
        "landing_site": (255, 0, 255),
    }

    def __init__(self, width: int = 640, height: int = 480, fps: int = 10):
        self.w = width
        self.h = height
        self.fps = fps
        self._frame_count = 0
        self._scenarios: List[Dict] = []
        self._current_scenario = 0

    def add_scenario(self, name: str, detections: List[Dict],
                     duration_frames: int = 50):
        """
        Add a test scenario.
        Each detection: {"class": "building", "bbox": (x1,y1,x2,y2), "conf": 0.9}
        """
        self._scenarios.append({
            "name": name,
            "detections": detections,
            "duration": duration_frames,
            "frames_played": 0,
        })

    def get_frame_and_detections(self) -> Tuple[np.ndarray, List[Detection]]:
        """Get a synthetic frame + detections for the current scenario."""
        frame = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        frame[:] = (40, 40, 40)  # dark grey background
        detections: List[Detection] = []

        # Add sky gradient
        for y in range(self.h // 2):
            blue = int(100 + (y / (self.h / 2)) * 100)
            frame[y, :] = (blue, 50, 30)

        if self._scenarios:
            scenario = self._scenarios[self._current_scenario]
            scenario["frames_played"] += 1

            # Draw scenario name
            cv2.putText(frame, f"Scenario: {scenario['name']}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2)

            for det_info in scenario["detections"]:
                cls = det_info["class"]
                x1, y1, x2, y2 = det_info["bbox"]
                conf = det_info.get("conf", 0.85)

                # Add some jitter to simulate movement
                jx = random.randint(-3, 3)
                jy = random.randint(-3, 3)
                bbox = (x1 + jx, y1 + jy, x2 + jx, y2 + jy)

                color = self.COLORS.get(cls, (200, 200, 200))
                cv2.rectangle(frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]),
                              color, 2)
                cv2.putText(frame, f"{cls} {conf:.2f}",
                            (bbox[0], bbox[1] - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

                detections.append(Detection(
                    class_name=cls, confidence=conf,
                    bbox=bbox, track_id=hash(cls) % 1000))

            # Advance scenario
            if scenario["frames_played"] >= scenario["duration"]:
                self._current_scenario = (
                    (self._current_scenario + 1) % len(self._scenarios))
                self._scenarios[self._current_scenario]["frames_played"] = 0
        else:
            cv2.putText(frame, "No scenarios loaded",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 0, 255), 2)

        # Frame counter
        self._frame_count += 1
        cv2.putText(frame, f"Frame: {self._frame_count}",
                    (self.w - 150, self.h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        return frame, detections


def create_test_scenarios() -> FakeCamera:
    """Create a FakeCamera with standard test scenarios."""
    cam = FakeCamera()

    # Scenario 1: Clear path
    cam.add_scenario("clear_path", [], duration_frames=30)

    # Scenario 2: Building in center
    cam.add_scenario("building_center", [
        {"class": "building", "bbox": (250, 100, 400, 400), "conf": 0.92},
    ], duration_frames=40)

    # Scenario 3: Bird crossing
    cam.add_scenario("bird_crossing", [
        {"class": "bird", "bbox": (280, 200, 360, 280), "conf": 0.75},
    ], duration_frames=20)

    # Scenario 4: Multiple obstacles
    cam.add_scenario("multi_obstacle", [
        {"class": "building", "bbox": (250, 50, 400, 450), "conf": 0.95},
        {"class": "human", "bbox": (100, 350, 150, 450), "conf": 0.80},
        {"class": "power_line", "bbox": (0, 200, 640, 220), "conf": 0.70},
    ], duration_frames=50)

    # Scenario 5: Landing pad visible
    cam.add_scenario("landing_pad", [
        {"class": "landing_site", "bbox": (280, 200, 360, 280), "conf": 0.88},
    ], duration_frames=40)

    return cam


if __name__ == "__main__":
    cam = create_test_scenarios()
    print("Running fake camera simulation (press 'q' to quit)...")
    while True:
        frame, dets = cam.get_frame_and_detections()
        cv2.imshow("SKY-LINE Fake Camera", frame)
        print(f"  Detections: {[d.class_name for d in dets]}")
        if cv2.waitKey(100) & 0xFF == ord('q'):
            break
    cv2.destroyAllWindows()
