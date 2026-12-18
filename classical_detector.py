import cv2
import numpy as np

# =========================
# CONFIGURATION
# =========================
IMAGE_PATH = "fruits.png"      # Set to None to capture 1 photo from laptop webcam
OUTPUT_PATH = "labeled_output.png"

MIN_OBJECT_AREA = 1200         # Ignore tiny noise specks (adjust for photo resolution)
WATERSHED_PEAK_RATIO = 0.45    # Lower = splits touching fruits more aggressively
MAX_MATCH_DISTANCE = 0.58      # Reject regions that don't match either prototype


def capture_from_webcam():
    """Press SPACE to capture a photo from the laptop webcam, or ESC to quit."""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam.")
    print("Position your 4-5 apples & 4-5 oranges. Press [SPACE] to capture.")
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        preview = frame.copy()
        cv2.putText(
            preview, "Press SPACE to capture photo", (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2
        )
        cv2.imshow("Webcam Capture", preview)
        key = cv2.waitKey(1) & 0xFF
        if key == 32:  # SPACE
            cap.release()
            cv2.destroyWindow("Webcam Capture")
            return frame
        elif key == 27:
            cap.release()
            cv2.destroyAllWindows()
            exit(0)


def segment_candidates(image):
    """Search image for candidate product regions using LAB chroma + Watershed."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    # Compute color chroma (ignores white/gray table & dark shadows)
    a_chan = lab[:, :, 1].astype(np.float32) - 128.0
    b_chan = lab[:, :, 2].astype(np.float32) - 128.0
    chroma = np.hypot(a_chan, b_chan)
    chroma_u8 = cv2.normalize(chroma, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    # Otsu threshold on chroma + saturation boost
    _, mask_chroma = cv2.threshold(chroma_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, mask_sat = cv2.threshold(hsv[:, :, 1], 45, 255, cv2.THRESH_BINARY)
    fg_mask = cv2.bitwise_and(mask_chroma, mask_sat)

    # Morphological cleanup (fill glossy reflections, remove speckles)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # Distance Transform + Watershed to separate touching fruits
    sure_bg = cv2.dilate(fg_mask, kernel, iterations=2)
    dist = cv2.distanceTransform(fg_mask, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist, WATERSHED_PEAK_RATIO * dist.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(sure_bg, sure_fg)

    _, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(image, markers)

    candidates = []
    erode_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    for marker_id in np.unique(markers):
        if marker_id <= 1:  # Skip background (1) and watershed boundaries (-1)
            continue

        region_mask = np.uint8(markers == marker_id) * 255
        area = cv2.countNonZero(region_mask)
        if area < MIN_OBJECT_AREA:
            continue

        contours, _ = cv2.findContours(region_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        cnt = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(cnt)
        perimeter = cv2.arcLength(cnt, True)
        circularity = (4 * np.pi * area) / (perimeter ** 2 + 1e-6)

        # Erode mask slightly so edge pixels don't pollute color descriptor
        core_mask = cv2.erode(region_mask, erode_kernel, iterations=1)
        if cv2.countNonZero(core_mask) < 100:
            core_mask = region_mask

        # Lightweight 2D Hue-Saturation histogram descriptor
        hist = cv2.calcHist([hsv], [0, 1], core_mask, [18, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist)

        candidates.append({
            "bbox": (x, y, w, h),
            "contour": cnt,
            "hist": hist.flatten(),
            "circularity": circularity,
            "area": area,
        })

    return candidates


def pick_references_by_click(image, candidates):
    """Let user click 1 Apple and 1 Orange to set the 1-shot prototypes."""
    prompts = [
        ("Apple", (0, 0, 255)),
        ("Orange", (0, 165, 255)),
    ]
    selected = {}
    display = image.copy()

    # Draw faint outlines around all found regions so user sees what is clickable
    for c in candidates:
        x, y, w, h = c["bbox"]
        cv2.rectangle(display, (x, y), (x + w, y + h), (200, 200, 200), 1)

    current_idx = [0]

    def on_click(event, mx, my, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN or current_idx[0] >= len(prompts):
            return
        # Find which candidate box was clicked
        for c in candidates:
            x, y, w, h = c["bbox"]
            if x <= mx <= x + w and y <= my <= y + h:
                label, color = prompts[current_idx[0]]
                selected[label] = c["hist"]
                cv2.rectangle(display, (x, y), (x + w, y + h), color, 3)
                cv2.putText(display, f"REF: {label}", (x, y - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                current_idx[0] += 1
                break

    win = "Click 1 APPLE, then click 1 ORANGE (or press 'a' for auto-cluster)"
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_click)

    while current_idx[0] < len(prompts):
        frame_show = display.copy()
        target_name, target_color = prompts[current_idx[0]]
        cv2.putText(
            frame_show, f"Step {current_idx[0] + 1}/2: Click one {target_name.upper()}",
            (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.85, target_color, 2
        )
        cv2.imshow(win, frame_show)
        key = cv2.waitKey(20) & 0xFF
        if key == ord("a"):
            cv2.destroyWindow(win)
            return auto_cluster_two_classes(candidates)
        elif key == 27:
            cv2.destroyWindow(win)
            exit(0)

    cv2.imshow(win, display)
    cv2.waitKey(350)
    cv2.destroyWindow(win)
    return selected


def auto_cluster_two_classes(candidates):
    """Fallback: unsupervised K-Means (K=2) grouping when no reference click is given."""
    if len(candidates) < 2:
        return {}
    features = np.array([c["hist"] for c in candidates], dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    _, labels, centers = cv2.kmeans(features, 2, None, criteria, 10, cv2.KMEANS_PP_CENTERS)
    return {"Product_A": centers[0], "Product_B": centers[1]}


def main():
    image = capture_from_webcam() if IMAGE_PATH is None else cv2.imread(IMAGE_PATH)
    if image is None:
        raise FileNotFoundError(f"Could not load image: {IMAGE_PATH}")

    # Resize very large phone photos so edge processing stays instant
    max_dim = 1000
    h, w = image.shape[:2]
    if max(h, w) > max_dim:
        scale = max_dim / max(h, w)
        image = cv2.resize(image, (int(w * scale), int(h * scale)))

    # 1. Search & describe candidate regions
    candidates = segment_candidates(image)
    print(f"Found {len(candidates)} candidate regions.")

    # 2. Get 1-shot reference descriptors (click 1 apple & 1 orange)
    prototypes = pick_references_by_click(image, candidates)

    # 3. Match every region against prototypes
    output = image.copy()
    counts = {name: 0 for name in prototypes}
    colors = {"Apple": (0, 0, 255), "Orange": (0, 165, 255),
              "Product_A": (255, 100, 0), "Product_B": (0, 200, 0)}

    for c in candidates:
        best_label = None
        best_dist = 1.0

        for label, proto_hist in prototypes.items():
            dist = cv2.compareHist(c["hist"], proto_hist, cv2.HISTCMP_BHATTACHARYYA)
            if dist < best_dist:
                best_dist = dist
                best_label = label

        if best_label is not None and best_dist <= MAX_MATCH_DISTANCE:
            counts[best_label] += 1
            score = (1.0 - best_dist) * 100
            x, y, bw, bh = c["bbox"]
            color = colors.get(best_label, (0, 255, 0))

            cv2.rectangle(output, (x, y), (x + bw, y + bh), color, 2)
            cv2.putText(
                output, f"{best_label} ({score:.0f}%)", (x, max(20, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
            )

    # Draw summary banner
    summary = " | ".join([f"{k}: {v}" for k, v in counts.items()])
    cv2.rectangle(output, (10, 10), (420, 50), (20, 20, 20), -1)
    cv2.putText(output, summary, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)

    cv2.imwrite(OUTPUT_PATH, output)
    print(f"Saved labeled result to {OUTPUT_PATH} -> {summary}")
    cv2.imshow("Classical CV Detection Result (Press any key to exit)", output)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
