# CCTV Project — Technical Reference

This project has **two independent tasks**. Both use OpenCV and NumPy. Neither shares models or data with the other.

**Common stack:** Python 3, OpenCV (`cv2`), NumPy.

---

# TASK 1 — Real-Time Conveyor Belt Monitor

**File:** `conveyor_monitor.py`
**What it does:** Monitors a webcam feed of a moving conveyor belt. Outputs three live metrics: object count (tripwire), individual object speed (cm/s), and belt surface speed (cm/s). Records annotated video to `demo_output.mp4`.

## Detection — YOLOv8n (Deep Learning)

- **Model:** YOLOv8n (nano) — pretrained on COCO, NOT custom-trained. The `.pt` file auto-downloads on first run.
- **Parameters:** ~3.2M | **FLOPs:** ~8.7G | **Layers:** ~225
- **Input resolution:** 640×640 (auto-letterboxed internally)
- **Confidence threshold:** 0.35

### Architecture (3 stages)

1. **Backbone — Modified CSPDarknet with C2f modules:** Extracts features at 3 scales (P3=80×80, P4=40×40, P5=20×20 for 640px input). C2f splits channels into two branches, routes one through bottleneck blocks, then concatenates — reuses features efficiently. 4 downsampling stages via stride-2 convolutions.

2. **Neck — PANet + FPN:** Top-down FPN path gives small-object layers semantic context. Bottom-up PAN path gives large-object layers fine spatial detail. Each merge uses a C2f fusion block.

3. **Head — Decoupled, Anchor-Free:** Separate branches for classification (Conv→Conv→Sigmoid) and box regression (Conv→Conv→DFL). Produces 8400 prediction cells across 3 scales.

### Activation Function — SiLU (Swish)

`SiLU(x) = x · sigmoid(x)`

Chosen over ReLU because: no dead neurons (smooth non-zero gradient everywhere), slight negative outputs allowed, ~1–2% mAP gain on COCO for negligible cost. Critical in a nano-sized network where every neuron counts.

### Loss Functions (3 terms, used during COCO training)

- **CIoU Loss (box regression):** Optimizes overlap + center distance + aspect ratio simultaneously. `L = 1 - IoU + (center_distance²/diagonal²) + aspect_penalty`. Always provides gradient even when boxes don't overlap.
- **BCE with Logits (classification):** Per-class binary cross-entropy, multi-label (not softmax).
- **Distribution Focal Loss / DFL (coordinates):** Predicts a probability distribution over discrete offsets instead of a single value. Handles ambiguous boundaries (blur, occlusion) better.
- **Total:** `L = 7.5·CIoU + 0.5·BCE + 1.5·DFL`

### Error Reduction Techniques

- Mosaic augmentation (4 images stitched, disabled last 10 epochs), MixUp blending
- Cosine annealing LR (0.01→0.0001), 3-epoch linear warmup
- EMA (exponential moving average of weights)
- NMS (non-maximum suppression) removes duplicate detections
- Task-Aligned Assigner (TAL) — assigns labels by both classification confidence and localization quality

### COCO Training Details (Ultralytics defaults, not ours)

- 330K images, 80 classes, 1.5M object instances
- Optimizer: SGD (momentum=0.937, weight_decay=0.0005), 500 epochs, batch=16
- Result: 37.3 mAP@0.5:0.95, 52.6 mAP@0.5
- **We use it as-is.** Irrelevant classes (person, bench, couch, bed, dining table) are filtered via `IGNORE_CLASSES` at inference.

## Tracking — ByteTrack

Assigns persistent `track_id` per object across frames. Chosen over DeepSORT because it needs no Re-ID CNN (near-zero overhead) and scores higher on MOT17 (80.3 vs 75.4 MOTA).

**How it works:** Two-pass IoU association:
1. Match high-confidence detections to existing tracks.
2. Match remaining low-confidence detections to unmatched tracks (recovers blurry/occluded objects).

**Kalman filter state:** `[x, y, aspect_ratio, height, vx, vy, v_aspect, v_height]` — predicts next position for robust matching.

## Counting — Virtual Tripwire

Vertical line at frame center (`x = width/2`). Counts when a track's center crosses it. Bidirectional. Each `track_id` counted at most once (stored in a set).

## Object Speed

6-frame sliding window. `speed = √(Δx² + Δy²) / pixels_per_cm / elapsed_time`. Deadband of 0.35 px/frame filters camera vibration noise.

## Belt Speed — Farneback Dense Optical Flow

Computes a displacement vector at every pixel (dense, not sparse like Lucas-Kanade).

**Math:** Approximates pixel neighborhoods as quadratic polynomials `f(x) ≈ xᵀAx + bᵀx + c`, solves displacement between frames.

**Config:** pyramid_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2.

**Sensor zone:** Bottom 30% of frame (belt surface area). All detected object bounding boxes are masked out so moving items don't inflate belt speed. CLAHE applied before flow to handle changing room light.

**Smoothing:** Pixels with flow < 0.15 px/frame discarded (noise). Median of remaining taken. 6-frame rolling average for stability.

## Frame Rate & Resolution

- Webcam set to 640×480 (matches YOLO's internal 640px, higher res adds latency without accuracy gain)
- Video recorded at 20 FPS
- Actual throughput: ~9–14 FPS on CPU (60–100ms YOLO + 5–10ms flow + ~3ms draw), 30+ FPS with GPU

## Calibration

Press `c` → click two points 10cm apart on a ruler → computes `pixels_per_cm = pixel_distance / 10`. All speeds convert via this ratio. Default estimate: 15 px/cm.

## Keyboard Controls

`c` = calibrate, `r` = reset count, `q` = quit and save video.

---

# TASK 2 — Classical Product Detector (Zero Neural Networks)

**File:** `classical_detector.py`
**What it does:** Detects, segments, and classifies fruits (apples vs oranges) in a single image using only classical computer vision. No neural network, no training, no pretrained weights.

**Input:** Either a saved image (`fruits.png`) or a photo captured from webcam (press SPACE).

## Segmentation Pipeline

```
Image → LAB chroma + HSV saturation → Otsu threshold → Binary mask
→ Morphological close (fill reflections) + open (remove speckles)
→ Distance Transform → Peak threshold → Watershed → Individual regions
```

### Step-by-step:

1. **Color isolation:** Convert to LAB, compute chroma = √(a*² + b*²). High chroma = colorful object, low = gray/white table. Also threshold HSV saturation > 45. AND both masks together.

2. **Morphological cleanup:** Elliptical kernel (7×7). Close fills holes from glossy reflections. Open removes speckles.

3. **Watershed (instance separation):** Distance transform finds center of each blob. Peaks above 45% of max (`WATERSHED_PEAK_RATIO=0.45`) become "sure foreground" markers. Watershed floods from each marker — ridgelines where floods meet become boundaries between touching fruits. Lower ratio = more aggressive splitting.

4. **Region filtering:** Discard regions smaller than 1200 pixels (`MIN_OBJECT_AREA`).

## Feature Descriptor — 2D Hue-Saturation Histogram

Each region gets an 18×16 = **288-dimensional** histogram (Hue: 18 bins, Saturation: 16 bins). Normalized to sum=1.

**Properties:** Rotation-invariant, scale-invariant, lighting-resilient (Value channel excluded). The region mask is eroded slightly before computing the histogram to avoid edge pixel contamination.

## Classification — 1-Shot Reference Matching

User clicks one apple and one orange to set reference prototypes. Each new region is matched to both references using **Bhattacharyya distance:**

`D = √(1 - Σ√(H₁(i)·H₂(i)))`

Range 0 (identical) to 1 (completely different). Threshold: 0.58. Best-matching label wins.

## Fallback — K-Means Clustering

If user presses `a` instead of clicking, K-Means (K=2) on histogram features auto-groups regions into two classes (labeled Product_A and Product_B).

## Output

Labeled bounding boxes with classification + confidence score. Summary banner shows counts. Saved to `labeled_output.png`.

---

# Key Differences Between Tasks

| Aspect | Task 1 (conveyor_monitor) | Task 2 (classical_detector) |
|---|---|---|
| Neural network | YOLOv8n (3.2M params) | None |
| Input | Live webcam stream | Single image |
| Tracking | ByteTrack (Kalman + IoU) | N/A |
| Segmentation | YOLO bounding boxes | LAB chroma + Watershed |
| Classification | COCO 80-class pretrained | Bhattacharyya histogram matching |
| Speed measurement | Optical flow + pixel tracking | N/A |
| Training data needed | None (pretrained COCO) | None (1-shot click or unsupervised) |
