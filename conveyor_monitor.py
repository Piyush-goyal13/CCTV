import time
from collections import defaultdict, deque
import cv2
import numpy as np
from ultralytics import YOLO

# =========================
# CONFIGURATION
# =========================
SOURCE = 0                     # 0 = Laptop webcam, or replace with "sample.mp4"
MODEL_NAME = "yolov8n.pt"      # Auto-downloads on first run
CONF_THRESHOLD = 0.35

# Ignore: person(0), bench(13), couch(57), bed(59), dining table(60)
IGNORE_CLASSES = {0, 13, 57, 59, 60}

PIXELS_PER_CM = 15.0           # Default estimate; press 'c' while running to calibrate
CALIBRATION_CM = 10.0          # Known distance (cm) you will click on your ruler

# Belt sensor zone (bottom strip of the frame for a side-view setup)
BELT_TOP_RATIO = 0.65
BELT_BOTTOM_RATIO = 0.95

SPEED_DEADBAND_PX = 0.35       # Below this px/frame, treat object movement as 0.0
OUTPUT_VIDEO = "demo_output.mp4"


def calibrate_with_ruler(frame, known_cm=10.0):
    """Click two points on a ruler (known_cm apart) to compute pixels_per_cm."""
    points = []
    clone = frame.copy()

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 2:
            points.append((x, y))
            cv2.circle(clone, (x, y), 6, (0, 255, 255), -1)
            if len(points) == 2:
                cv2.line(clone, points[0], points[1], (0, 255, 255), 2)

    win_name = f"Calibration: Click 2 points {known_cm:.0f} cm apart (ESC to cancel)"
    cv2.namedWindow(win_name)
    cv2.setMouseCallback(win_name, on_mouse)

    while True:
        cv2.imshow(win_name, clone)
        key = cv2.waitKey(20) & 0xFF
        if key == 27:  # ESC
            cv2.destroyWindow(win_name)
            return None
        if len(points) == 2:
            cv2.imshow(win_name, clone)
            cv2.waitKey(400)
            cv2.destroyWindow(win_name)
            px_dist = np.hypot(points[1][0] - points[0][0], points[1][1] - points[0][1])
            return px_dist / known_cm if px_dist > 5 else None


def main():
    global PIXELS_PER_CM

    model = YOLO(MODEL_NAME)
    cap = cv2.VideoCapture(SOURCE)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        raise RuntimeError("Could not open webcam. Check camera permissions or index.")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    line_x = width // 2

    roi_y1 = int(height * BELT_TOP_RATIO)
    roi_y2 = int(height * BELT_BOTTOM_RATIO)

    # Video recorder (saves cleanly even if screen recording lags)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, 20.0, (width, height))

    # CLAHE makes optical flow resilient to changing room lighting
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    # State variables
    total_count = 0
    counted_ids = set()
    track_history = defaultdict(lambda: deque(maxlen=6))
    prev_x_map = {}
    belt_speed_history = deque(maxlen=6)

    prev_belt_gray = None
    prev_time = time.perf_counter()

    print("Running... Controls: [c] Calibrate ruler | [r] Reset count | [q] Quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        now = time.perf_counter()
        dt = max(now - prev_time, 1e-3)
        prev_time = now
        fps = 1.0 / dt

        # 1. Object Detection + ByteTrack
        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=CONF_THRESHOLD,
            verbose=False,
        )

        # Mask to exclude tracked objects from belt optical flow
        belt_mask = np.ones((roi_y2 - roi_y1, width), dtype=bool)
        active_objects = []

        if results[0].boxes is not None and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            ids = results[0].boxes.id.int().cpu().tolist()
            clss = results[0].boxes.cls.int().cpu().tolist()

            for box, track_id, cls_id in zip(boxes, ids, clss):
                # Skip ignored classes BEFORE masking the belt
                if cls_id in IGNORE_CLASSES:
                    continue

                x1, y1, x2, y2 = map(int, box)

                # Mask only tracked objects out of the belt ROI
                my1 = max(0, y1 - roi_y1)
                my2 = min(roi_y2 - roi_y1, y2 - roi_y1)
                mx1 = max(0, x1)
                mx2 = min(width, x2)
                if my2 > my1 and mx2 > mx1:
                    belt_mask[my1:my2, mx1:mx2] = False

                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                # 2. Virtual Tripwire Counting (bidirectional, no double-counting)
                if track_id in prev_x_map:
                    prev_x = prev_x_map[track_id]
                    crossed = (prev_x < line_x <= cx) or (prev_x > line_x >= cx)
                    if crossed and track_id not in counted_ids:
                        total_count += 1
                        counted_ids.add(track_id)
                prev_x_map[track_id] = cx

                # 3. Individual Object Speed (cm/s)
                track_history[track_id].append((cx, cy, now))
                obj_speed_cm_s = 0.0
                if len(track_history[track_id]) >= 2:
                    old_x, old_y, old_t = track_history[track_id][0]
                    elapsed = max(now - old_t, 1e-3)
                    px_dist = np.hypot(cx - old_x, cy - old_y)
                    px_per_frame = px_dist / (len(track_history[track_id]) - 1)
                    if px_per_frame >= SPEED_DEADBAND_PX:
                        obj_speed_cm_s = (px_dist / PIXELS_PER_CM) / elapsed

                label = model.names[cls_id]
                active_objects.append((x1, y1, x2, y2, track_id, label, obj_speed_cm_s))

        # 4. Belt Speed via Dense Optical Flow (masked + CLAHE)
        belt_roi = frame[roi_y1:roi_y2, :]
        belt_gray = clahe.apply(cv2.cvtColor(belt_roi, cv2.COLOR_BGR2GRAY))
        belt_speed_cm_s = 0.0
        debug_flow = 0.0

        if prev_belt_gray is not None:
            flow = cv2.calcOpticalFlowFarneback(
                prev_belt_gray, belt_gray, None,
                pyr_scale=0.5, levels=3, winsize=15,
                iterations=3, poly_n=5, poly_sigma=1.2, flags=0
            )
            # Measure movement magnitude in any direction (handles angled cameras)
            mag = np.hypot(flow[..., 0], flow[..., 1])
            valid_mag = mag[belt_mask]

            if valid_mag.size > 50:
                moving_px = valid_mag[valid_mag > 0.15]
                if moving_px.size > 30:
                    debug_flow = float(np.median(moving_px))
                    raw_belt_speed = (debug_flow / PIXELS_PER_CM) / dt
                    belt_speed_history.append(raw_belt_speed)
                else:
                    belt_speed_history.append(0.0)
            else:
                belt_speed_history.append(0.0)

            belt_speed_cm_s = float(np.mean(belt_speed_history))

        prev_belt_gray = belt_gray

        # =========================
        # DRAW HUD OVERLAY
        # =========================
        # Belt sensor zone
        cv2.rectangle(frame, (0, roi_y1), (width - 1, roi_y2), (255, 180, 0), 1)
        cv2.putText(
            frame, "BELT SPEED SENSOR ZONE", (10, roi_y1 - 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 180, 0), 1
        )
        cv2.putText(
            frame, f"Raw flow: {debug_flow:.2f} px", (220, roi_y1 - 6),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1
        )

        # Tripwire line
        cv2.line(frame, (line_x, 0), (line_x, height), (0, 255, 255), 2)

        # Detected objects + individual speeds
        for x1, y1, x2, y2, track_id, label, speed in active_objects:
            color = (0, 255, 0) if track_id in counted_ids else (255, 100, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            text = f"ID {track_id} {label}: {speed:.1f} cm/s"
            cv2.putText(
                frame, text, (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
            )

        # Top-left live metrics panel
        cv2.rectangle(frame, (10, 10), (285, 110), (20, 20, 20), -1)
        cv2.putText(frame, f"OBJECTS PASSED: {total_count}", (20, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        cv2.putText(frame, f"BELT SPEED: {belt_speed_cm_s:.1f} cm/s", (20, 68),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2)
        cv2.putText(frame, f"FPS: {fps:.1f} | {PIXELS_PER_CM:.1f} px/cm", (20, 96),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        writer.write(frame)
        cv2.imshow("Conveyor Belt Monitor", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            total_count = 0
            counted_ids.clear()
        elif key == ord("c"):
            new_ppc = calibrate_with_ruler(frame, CALIBRATION_CM)
            if new_ppc is not None:
                PIXELS_PER_CM = new_ppc
                print(f"Calibrated: {PIXELS_PER_CM:.2f} pixels/cm")

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"Saved recording to {OUTPUT_VIDEO}")


if __name__ == "__main__":
    main()