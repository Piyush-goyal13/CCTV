# Real-Time Conveyor Belt Monitor

A real-time computer vision system that monitors a moving conveyor belt from a single camera feed and outputs three live metrics:

1. **Objects Passed:** Total count of items crossing the line.
2. **Individual Object Speed:** Live speed (`cm/s`) of each tracked item.
3. **Belt Speed:** Live speed (`cm/s`) of the moving surface itself.

---

## Plan of Action

1. **Physical Setup:** Recreate a tabletop conveyor belt using a textured towel pulled across a flat surface in front of a laptop webcam, with everyday household objects (bottles, mugs, fruit, etc.) placed on top.
2. **Object Detection & Tracking:** Use **YOLOv8n** paired with **ByteTrack** to detect items and assign each a persistent `track_id`, separating touching objects cleanly.
3. **Counting & Object Speed:** Place a virtual tripwire at the center of the frame. Increment the count once per `track_id` upon crossing, and compute each object's speed from its smoothed displacement over recent frames.
4. **Belt Speed Estimation:** Use **Farneback Dense Optical Flow** inside a dedicated bottom sensor zone, masking out all detected object bounding boxes so moving or sliding items do not distort the belt speed reading.
5. **Calibration & Recording:** Provide an interactive ruler calibration tool (`c` key) to convert pixel displacement into real-world `cm/s`, and automatically record the annotated feed to `demo_output.mp4`.

---

## Handling Real-World Edge Cases

| Challenge | Solution Implemented |
| :--- | :--- |
| **Touching objects** | Uses YOLO object detection instead of basic contour/blob detection, keeping adjacent items separate. |
| **Belt slowing or stopping** | Optical flow naturally drops toward zero; a deadband threshold filters out camera sensor noise so a stopped belt reads `0.0 cm/s`. |
| **Changing light** | Applies **CLAHE** (Contrast Limited Adaptive Histogram Equalization) to the belt sensor zone before computing optical flow. |
| **Uneven spacing / pauses** | Tracks each item by `track_id` and logs counted IDs in a set so pausing on the tripwire never causes double-counting. |
| **Background / hands in frame** | Ignores background furniture and person classes before masking the belt sensor zone. |

---

## Setup & Usage

### 1. Install Dependencies
```bash
pip install ultralytics opencv-python numpy
```

### 2. Run the Monitor
```bash
python conveyor_monitor.py
```
*(The pretrained `yolov8n.pt` model downloads automatically on the first run.)*

### 3. Keyboard Controls
* **`c`** — Calibrate scale: click two points `10 cm` apart on a ruler placed along the belt.
* **`r`** — Reset the object counter to `0`.
* **`q`** — Quit and save the annotated recording to `demo_output.mp4`.

---

## In My Own Words

To recreate a factory conveyor line without specialized hardware, I used my laptop's built-in webcam in a side-view setup and a pulled towel as the moving belt. Separating object tracking from belt speed measurement was the most interesting part of the build—at first, the detector's bounding boxes were masking out the belt sensor zone, which kept the belt speed stuck at zero. Filtering out background classes, applying CLAHE for lighting consistency, and masking only the tracked objects solved the issue and gave stable, real-time readings even when the belt slowed down or stopped completely.