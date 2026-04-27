"""
SKY-LINE — Perception Engine
YOLOv8n inference on Jetson Nano with TensorRT acceleration.
Captures frames from CSI camera and produces Detection objects.
"""

from typing import List, Optional, Tuple

import cv2
import numpy as np

from .threat_assessor import Detection


class PerceptionEngine:
    """YOLO-based object detection with camera capture."""

    def __init__(self, config: dict, logger=None):
        pc = config.get("perception", {})
        self.model_path = pc.get("model_path", "models/yolov8n_skyline.engine")
        self.fallback_path = pc.get("model_fallback_path", "models/yolov8n_skyline.pt")
        self.conf_threshold = pc.get("confidence_threshold", 0.40)
        self.input_size = tuple(pc.get("input_size", [416, 416]))
        self.device = pc.get("device", 0)
        self.use_tracker = pc.get("use_tracker", True)
        self.tracker_type = pc.get("tracker_type", "bytetrack")
        self.gst_pipeline = pc.get("camera_gstreamer", "")
        self.cam_source = pc.get("camera_source", 0)

        cc = config.get("classes", {})
        self.class_names = cc.get("names", {
            0: "bird", 1: "building", 2: "power_line",
            3: "bus", 4: "human", 5: "landing_site",
        })

        self.log = logger
        self.model = None
        self.cap = None
        self.frame_w = 640
        self.frame_h = 480

    def initialise(self) -> bool:
        """Load YOLO model and open camera."""
        try:
            from ultralytics import YOLO
            # Try TensorRT engine first, fall back to PyTorch
            import os
            if os.path.exists(self.model_path):
                self.model = YOLO(self.model_path)
                self._log(f"Loaded TensorRT model: {self.model_path}")
            elif os.path.exists(self.fallback_path):
                self.model = YOLO(self.fallback_path)
                self._log(f"Loaded PyTorch model: {self.fallback_path}")
            else:
                self._log("No model file found — using yolov8n.pt default")
                self.model = YOLO("yolov8n.pt")
        except Exception as e:
            self._log(f"Model load failed: {e}")
            return False

        try:
            if self.gst_pipeline:
                self.cap = cv2.VideoCapture(self.gst_pipeline, cv2.CAP_GSTREAMER)
            else:
                self.cap = cv2.VideoCapture(self.cam_source)
            if self.cap.isOpened():
                self.frame_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                self.frame_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                self._log(f"Camera opened: {self.frame_w}x{self.frame_h}")
            else:
                self._log("Camera failed to open — perception will use dummy frames")
        except Exception as e:
            self._log(f"Camera init failed: {e}")

        return self.model is not None

    def get_frame_and_detections(self) -> Tuple[Optional[np.ndarray], List[Detection]]:
        """Capture a frame and run YOLO inference."""
        frame = self._capture_frame()
        if frame is None:
            return None, []

        detections = self._run_inference(frame)
        return frame, detections

    def release(self):
        if self.cap and self.cap.isOpened():
            self.cap.release()

    # ---- Internal ----

    def _capture_frame(self) -> Optional[np.ndarray]:
        if self.cap is None or not self.cap.isOpened():
            return None
        ret, frame = self.cap.read()
        return frame if ret else None

    def _run_inference(self, frame: np.ndarray) -> List[Detection]:
        """Run YOLO on a frame and return Detection objects."""
        if self.model is None:
            return []

        try:
            if self.use_tracker:
                results = self.model.track(
                    frame, imgsz=self.input_size[0],
                    conf=self.conf_threshold,
                    device=self.device,
                    tracker=f"{self.tracker_type}.yaml",
                    persist=True, verbose=False,
                )
            else:
                results = self.model.predict(
                    frame, imgsz=self.input_size[0],
                    conf=self.conf_threshold,
                    device=self.device, verbose=False,
                )
        except Exception as e:
            self._log(f"Inference error: {e}")
            return []

        detections: List[Detection] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for i in range(len(boxes)):
                cls_id = int(boxes.cls[i].item())
                conf = float(boxes.conf[i].item())
                x1, y1, x2, y2 = boxes.xyxy[i].tolist()
                track_id = None
                if boxes.id is not None:
                    track_id = int(boxes.id[i].item())

                class_name = self.class_names.get(cls_id, f"class_{cls_id}")
                detections.append(Detection(
                    class_name=class_name,
                    confidence=conf,
                    bbox=(int(x1), int(y1), int(x2), int(y2)),
                    track_id=track_id,
                ))

        return detections

    def _log(self, msg: str):
        if self.log:
            self.log.info(msg)
        else:
            print(f"[Perception] {msg}")
