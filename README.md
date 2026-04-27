# SKY-LINE — AI-Assisted Autonomous Medical Delivery Drone

> GPS waypoint navigation + YOLOv8 obstacle avoidance on NVIDIA Jetson Nano

## Hardware Stack

| Component | Model |
|-----------|-------|
| Frame | F450 quadcopter |
| Flight Controller | SpeedyBee F405 (ArduPilot) |
| Companion Computer | NVIDIA Jetson Nano 4GB |
| Camera | Arducam IMX219 autofocus |
| GPS / Compass | BN-880 |
| RC Override | FlySky FS-i6 |
| Telemetry | 433 MHz |

## Architecture

**Global planner** (GPS waypoints A→B) + **Local reactive avoidance** (YOLO sectors).

The Jetson Nano runs perception + high-level autonomy; the F405 handles stabilization + PID.

## Detection Classes

| # | Class | Weight | Notes |
|---|-------|--------|-------|
| 0 | bird | 0.40 | Fast persistence decay |
| 1 | building | 0.95 | Static, large |
| 2 | power_line | 1.00 | Highest priority — thin, hard to detect |
| 3 | bus | 0.70 | Urban traffic |
| 4 | human | 0.80 | Safety-critical |
| 5 | landing_site | 0.00 | Target, not obstacle |

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download training data
```bash
python data/download_datasets.py all
```

### 3. Train YOLO model
```bash
python data/train_model.py train --epochs 100 --imgsz 416
```

### 4. Export to TensorRT (on Jetson Nano)
```bash
python data/train_model.py export --imgsz 416
cp runs/train/skyline_yolov8n/weights/best.engine models/yolov8n_skyline.engine
```

### 5. Run mission
```bash
python -m src.main config/mission_config.yaml
```

### 6. Run tests
```bash
python -m pytest tests/ -v
```

## Module Structure

```
skyline/
├── config/mission_config.yaml    # All tunable parameters
├── src/
│   ├── main.py                   # Entry point
│   ├── mission_manager.py        # 9-state machine
│   ├── mavlink_interface.py      # pymavlink comms
│   ├── perception.py             # YOLOv8n inference
│   ├── threat_assessor.py        # Multi-factor scoring
│   ├── avoidance_planner.py      # Sector-based avoidance
│   ├── navigation.py             # GPS waypoint engine
│   ├── landing_detector.py       # Precision landing
│   ├── safety_monitor.py         # Failsafe logic
│   └── logger.py                 # JSON-lines flight log
├── data/                         # Dataset tools
├── models/                       # YOLO weights
├── tests/                        # Unit + integration tests
└── sim/                          # SITL simulation tools
```

## State Machine

```
PREFLIGHT → TAKEOFF → CRUISE ⇄ AVOID ⇄ REJOIN
                         ↓
                  LANDING_SEARCH → LAND → DROP_PAYLOAD
                         
Any state → FAILSAFE (on RC override, low battery, GPS loss, MAVLink timeout)
```

## Threat Score Formula

```
T = W_class × Confidence × AreaRatio × Persistence × CenterProximity
```

## Development Roadmap

1. **Unit tests** — threat, avoidance, navigation (no hardware)
2. **SITL** — ArduPilot simulator + fake camera
3. **Bench test** — real hardware, props off
4. **Field test** — open area → controlled obstacles → full mission

## License

MIT
