# Technical Documentation — CCTV Conveyor Belt Monitor

This document covers the neural network architecture, classical vision pipeline, training methodology, loss functions, and design rationale behind every component in this project.

---

## Table of Contents

1. [Project Architecture Overview](#1-project-architecture-overview)
2. [Neural Network — YOLOv8n](#2-neural-network--yolov8n)
3. [Training Details — COCO Dataset](#3-training-details--coco-dataset)
4. [Object Tracking — ByteTrack](#4-object-tracking--bytetrack)
5. [Belt Speed — Farneback Dense Optical Flow](#5-belt-speed--farneback-dense-optical-flow)
6. [Classical Detector Pipeline](#6-classical-detector-pipeline)
7. [Frame Rate & Real-Time Pipeline](#7-frame-rate--real-time-pipeline)
8. [Calibration & Measurement](#8-calibration--measurement)
9. [Summary of All Functions Used](#9-summary-of-all-functions-used)

---

## 1. Project Architecture Overview

The project comprises two independent vision pipelines:

| Module | File | Approach |
| :--- | :--- | :--- |
| **Conveyor Belt Monitor** | `conveyor_monitor.py` | Deep learning (YOLOv8n) + Optical Flow |
| **Classical Product Detector** | `classical_detector.py` | Zero neural-network, pure classical CV |

The conveyor monitor runs in real-time on a webcam feed, while the classical detector operates on a single captured or loaded image.

---

## 2. Neural Network — YOLOv8n

### 2.1 Why YOLOv8n

YOLOv8n (nano) was chosen because:

- **Single-pass detection** — YOLO processes the full image in one forward pass, unlike two-stage detectors (Faster R-CNN) that first propose regions, then classify. This is critical for real-time conveyor monitoring.
- **Nano variant** — With ~3.2 million parameters and ~8.7 GFLOPs, it runs comfortably on a laptop CPU/integrated GPU at 20+ FPS without a dedicated NVIDIA GPU.
- **Built-in tracking API** — Ultralytics wraps ByteTrack directly into `model.track()`, keeping the codebase minimal.

### 2.2 Network Architecture (225 Layers)

YOLOv8n is an anchor-free, decoupled-head detector with approximately **225 layers** organized into three stages:

#### Backbone — Modified CSPDarknet

The backbone extracts multi-scale feature maps from the raw input image.

| Component | Description |
| :--- | :--- |
| **Stem** | A single `Conv2d(3, 16, 3, stride=2)` → `BatchNorm` → `SiLU` block that halves spatial resolution immediately. |
| **C2f Modules** | Cross Stage Partial blocks with 2 flowing branches (C2f). Each splits the channel dimension, routes one half through N bottleneck blocks, then concatenates both halves. This reuses features from earlier layers without redundant computation. |
| **Downsampling** | Between stages, `Conv2d(stride=2)` halves spatial dimensions and doubles channels. The backbone produces feature maps at 3 scales: P3 (1/8), P4 (1/16), P5 (1/32). |

The backbone has **4 downsampling stages**, producing feature maps at resolutions of 80×80, 40×40, and 20×20 (for a 640×640 input).

#### Neck — PANet (Path Aggregation Network) with FPN

The neck merges multi-scale features so small and large objects are detected with equal confidence.

- **Top-down FPN path**: P5 features are upsampled and concatenated with P4, then P4 with P3. This gives small-object layers access to high-level semantic information.
- **Bottom-up PAN path**: P3 features are downsampled and concatenated back with P4, then P4 with P5. This gives large-object layers access to fine spatial details.
- Each merge point uses a **C2f module** to fuse the concatenated channels.

#### Head — Decoupled Anchor-Free Head

Unlike YOLOv5's coupled head, YOLOv8 uses a **decoupled head** — separate branches for classification and bounding-box regression:

- **Classification branch**: `Conv → Conv → Sigmoid` outputs per-class confidence scores.
- **Regression branch**: `Conv → Conv → Distribution Focal Loss (DFL)` outputs bounding-box coordinates as a probability distribution over discrete offsets, rather than direct coordinate values.

Each of the 3 scale levels (P3, P4, P5) has its own decoupled head, giving a total of **8400 prediction cells** (80×80 + 40×40 + 20×20) for a 640×640 input.

### 2.3 Activation Function — SiLU (Swish)

Every convolutional block in YOLOv8n uses **SiLU** (Sigmoid Linear Unit), also known as **Swish**:

```
SiLU(x) = x · σ(x) = x · (1 / (1 + e^(-x)))
```

**Why SiLU over ReLU:**

| Property | ReLU | SiLU |
| :--- | :--- | :--- |
| Dead neurons (gradient = 0 for x < 0) | Yes | No — smooth, non-zero gradient everywhere |
| Output range | [0, ∞) | (-0.278, ∞) — slight negative values allowed |
| Smoothness | Piecewise linear, non-differentiable at 0 | Smooth everywhere — better gradient flow |
| Accuracy vs compute | Minimal compute | ~1–2% mAP gain on COCO for negligible extra cost |

SiLU avoids the "dying ReLU" problem where neurons permanently output zero, which matters in a compact nano-sized network where every neuron counts.

### 2.4 Loss Functions

YOLOv8 uses a composite loss with three terms during training:

#### a) CIoU Loss (Complete Intersection over Union) — Bounding Box Regression

```
L_CIoU = 1 - IoU + (ρ²(b, b_gt) / c²) + αv
```

Where:
- `ρ(b, b_gt)` = Euclidean distance between predicted and ground-truth box centers
- `c` = diagonal length of the smallest enclosing box
- `v` = aspect ratio consistency term: `(4/π²)(arctan(w_gt/h_gt) - arctan(w/h))²`
- `α` = balancing weight: `v / ((1 - IoU) + v)`

**Why CIoU** — It simultaneously optimizes overlap (IoU), center distance, and aspect ratio. Standard IoU loss has zero gradient when boxes don't overlap; CIoU always provides a learning signal.

#### b) Binary Cross-Entropy with Logits — Classification

```
L_cls = -[y · log(σ(x)) + (1-y) · log(1 - σ(x))]
```

Applied independently per class (multi-label), not softmax. This allows the same detection to carry multiple labels (e.g., "animal" and "dog"), though for COCO each object typically has one label.

#### c) Distribution Focal Loss (DFL) — Box Coordinate Distribution

Instead of regressing a single coordinate value, YOLOv8 predicts a **discrete probability distribution** over possible offsets and applies:

```
L_DFL = -((y_{i+1} - y) · log(S_i) + (y - y_i) · log(S_{i+1}))
```

Where `S_i` is the softmax probability at position `i`, and `y` is the continuous target value falling between discrete bins `y_i` and `y_{i+1}`.

**Why DFL** — Real object boundaries are often ambiguous (blurry edges, occlusion). A distribution captures this uncertainty better than a single value, reducing localization error on ambiguous boundaries.

#### d) Total Training Loss

```
L_total = λ_box · L_CIoU + λ_cls · L_BCE + λ_dfl · L_DFL
```

Default weights: `λ_box = 7.5`, `λ_cls = 0.5`, `λ_dfl = 1.5`.

### 2.5 Error Reduction Techniques in YOLOv8

| Technique | Purpose |
| :--- | :--- |
| **Mosaic augmentation** (during training) | Stitches 4 images into one, forcing the model to handle varied scales and contexts. Disabled in the last 10 epochs for fine-tuning. |
| **MixUp augmentation** | Blends two images with a random ratio, acting as a regularizer. |
| **Cosine annealing LR schedule** | Learning rate decays following a cosine curve, reducing oscillation near convergence. |
| **Warmup** | First 3 epochs use a linearly increasing learning rate to avoid early gradient explosion. |
| **Exponential Moving Average (EMA)** | Maintains a smoothed copy of model weights, reducing noise and improving final accuracy. |
| **Non-Maximum Suppression (NMS)** | Post-processing step that removes duplicate overlapping detections by keeping only the highest-confidence box per object. |
| **Task-Aligned Assigner (TAL)** | Replaces the older IoU-based label assignment. TAL scores each anchor by both classification confidence and localization quality, aligning the two tasks so the best-localized anchor gets the strongest classification signal. |

---

## 3. Training Details — COCO Dataset

This project uses the **pretrained `yolov8n.pt` weights** published by Ultralytics, trained on the **Microsoft COCO** dataset. No custom training or fine-tuning was performed — the model is used off-the-shelf.

### 3.1 COCO Dataset Overview

| Property | Value |
| :--- | :--- |
| Full name | Microsoft Common Objects in Context |
| Images | ~330,000 (118K train, 5K val, 41K test) |
| Object classes | **80 categories** (person, car, bottle, cup, apple, etc.) |
| Annotations | 1.5 million object instances with bounding boxes |
| Image diversity | Indoor, outdoor, cluttered scenes, varying lighting, occlusion |

### 3.2 Training Hyperparameters (Ultralytics Defaults for YOLOv8n)

| Parameter | Value |
| :--- | :--- |
| Input resolution | 640 × 640 |
| Optimizer | SGD with momentum 0.937, weight decay 0.0005 |
| Initial learning rate | 0.01 |
| Final learning rate | 0.01 × 0.01 = 0.0001 (cosine annealing) |
| Batch size | 16 per GPU |
| Epochs | 500 |
| Warmup epochs | 3 |
| Warmup momentum | 0.8 → 0.937 |
| NMS IoU threshold | 0.7 |
| Confidence threshold | 0.001 (during validation) / **0.35** (in our project) |

### 3.3 Why Pretrained and Not Custom-Trained

- COCO's 80 classes already cover the objects we need: bottles, cups, fruits, and miscellaneous household items.
- Training YOLOv8n from scratch requires a GPU cluster and days of compute. The pretrained weights give us 37.3 mAP@0.5:0.95 on COCO out of the box.
- Our `IGNORE_CLASSES` filter (person, bench, couch, bed, dining table) removes irrelevant detections at inference time — no retraining needed.

### 3.4 Model Performance Metrics

| Metric | YOLOv8n on COCO val |
| :--- | :--- |
| mAP@0.5 | 52.6% |
| mAP@0.5:0.95 | 37.3% |
| Parameters | 3.2M |
| FLOPs | 8.7G |
| Inference (CPU) | ~80 ms/frame |
| Inference (GPU) | ~6 ms/frame |

---

## 4. Object Tracking — ByteTrack

After detection, **ByteTrack** assigns a persistent `track_id` to each object across frames.

### 4.1 Why ByteTrack Over DeepSORT

| Feature | DeepSORT | ByteTrack |
| :--- | :--- | :--- |
| Re-ID network | Requires a separate CNN to match appearances | None — uses only bounding-box IoU and Kalman filter |
| Speed overhead | Adds 5–10 ms/frame for the Re-ID pass | Near-zero overhead |
| Low-confidence detections | Discards them | **Keeps them** as secondary candidates, reducing missed tracks |
| Accuracy (MOT17) | 75.4 MOTA | 80.3 MOTA |

ByteTrack's key innovation is a **two-pass association**:
1. First pass: matches high-confidence detections to existing tracks using IoU.
2. Second pass: matches remaining low-confidence detections to unmatched tracks, recovering objects that were momentarily blurry or partially occluded.

### 4.2 Kalman Filter State

ByteTrack maintains a Kalman filter per track with an 8-dimensional state vector:

```
[x_center, y_center, aspect_ratio, height, vx, vy, v_aspect, v_height]
```

This predicts each object's next position, making IoU-based matching robust even when the belt moves objects at speed.

### 4.3 Tripwire Counting Logic

A virtual vertical line is placed at `x = frame_width / 2`. The counting logic:

```python
crossed = (prev_x < line_x <= cx) or (prev_x > line_x >= cx)
if crossed and track_id not in counted_ids:
    total_count += 1
```

- **Bidirectional**: counts objects moving left-to-right and right-to-left.
- **Deduplication**: `counted_ids` is a set of `track_id` values, so an object pausing or oscillating on the tripwire is counted exactly once.

---

## 5. Belt Speed — Farneback Dense Optical Flow

### 5.1 Algorithm

The Farneback method approximates each pixel's neighborhood as a **quadratic polynomial**:

```
f(x) ≈ xᵀAx + bᵀx + c
```

Between two frames, the displacement `d` at each pixel is solved by:

```
A · d = -(b₂ - b₁) / 2
```

This yields a **dense flow field** — a displacement vector `(dx, dy)` at every pixel, unlike sparse methods (Lucas-Kanade) that only track selected keypoints.

### 5.2 Configuration Used

```python
cv2.calcOpticalFlowFarneback(
    prev_gray, curr_gray, None,
    pyr_scale=0.5,     # Each pyramid level is half the previous
    levels=3,           # 3 pyramid levels to handle large displacements
    winsize=15,         # 15×15 pixel window for polynomial expansion
    iterations=3,       # 3 refinement iterations per level
    poly_n=5,           # 5×5 pixel neighborhood for polynomial fit
    poly_sigma=1.2,     # Gaussian sigma for polynomial smoothing
    flags=0
)
```

### 5.3 Why a Sensor Zone + Object Masking

- The belt sensor zone is restricted to the **bottom 30%** of the frame (`BELT_TOP_RATIO=0.65` to `BELT_BOTTOM_RATIO=0.95`), where the belt surface is most visible in a side-view setup.
- All detected object bounding boxes are **masked out** from the flow computation. Without this, moving items would inflate the belt speed reading.
- **CLAHE** (Contrast Limited Adaptive Histogram Equalization) is applied to the sensor zone before computing flow, normalizing brightness so changing room lighting doesn't cause false motion readings.

### 5.4 Deadband & Smoothing

- Pixels with flow magnitude < `0.15 px/frame` are discarded (camera sensor noise floor).
- The **median** of remaining magnitudes is taken (robust to outlier pixels).
- Belt speed is smoothed over a **6-frame rolling average** (`deque(maxlen=6)`) to filter out per-frame jitter.

---

## 6. Classical Detector Pipeline

`classical_detector.py` uses **zero neural networks** — only handcrafted features and traditional algorithms.

### 6.1 Color Space Conversion

The image is converted to two color spaces:

| Space | Channels Used | Purpose |
| :--- | :--- | :--- |
| **CIE LAB** | a* (green-red), b* (blue-yellow) | Compute **chroma** = √(a² + b²) to isolate colorful objects from a gray/white table background |
| **HSV** | Hue, Saturation | Saturation mask filters out low-color regions; Hue-Saturation histograms serve as the product descriptor |

### 6.2 Segmentation Pipeline

```
Raw Image
  → LAB chroma + HSV saturation → Otsu threshold → Binary foreground mask
  → Morphological close (fill reflections) → Morphological open (remove speckles)
  → Distance Transform → Peak thresholding → Sure foreground markers
  → Watershed algorithm → Individual region labels
```

### 6.3 Watershed Algorithm — Separating Touching Objects

The Watershed algorithm treats the distance transform as a topographic surface:
- **Peaks** (sure foreground markers) = centers of individual fruits.
- **Flooding** from each peak fills outward until meeting another region's flood.
- The **ridgeline** where floods meet becomes the segmentation boundary.

`WATERSHED_PEAK_RATIO = 0.45` controls how aggressively touching fruits are split. Lower values create more peaks, splitting more aggressively.

### 6.4 Feature Descriptor — 2D Hue-Saturation Histogram

Each segmented region is described by an 18×16 = **288-dimensional** histogram over Hue (18 bins covering 0–180°) and Saturation (16 bins covering 0–255).

This descriptor is:
- **Rotation-invariant** — Hue and Saturation don't change with object orientation.
- **Scale-invariant** — Histogram is normalized to sum to 1.
- **Lighting-resilient** — The Value channel is excluded, so brightness changes don't affect matching.

### 6.5 Matching — Bhattacharyya Distance

Each candidate region is matched against 1-shot reference prototypes using:

```
D_Bhattacharyya(H₁, H₂) = √(1 - Σ √(H₁(i) · H₂(i)))
```

- Range: 0 (identical) to 1 (completely different).
- Threshold: `MAX_MATCH_DISTANCE = 0.58` — regions scoring above this are rejected as unknown.
- The best-matching prototype label (Apple or Orange) is assigned.

### 6.6 Fallback — K-Means Clustering

If the user presses `a` instead of clicking references, the system falls back to unsupervised **K-Means (K=2)** on the histogram descriptors to automatically separate two product groups.

---

## 7. Frame Rate & Real-Time Pipeline

### 7.1 Target Frame Rate

The video writer records at a fixed **20 FPS**:

```python
writer = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, 20.0, (width, height))
```

The actual processing loop runs as fast as the hardware allows. On a typical laptop:

| Component | Time per Frame |
| :--- | :--- |
| YOLOv8n inference (CPU) | ~60–100 ms |
| ByteTrack association | ~1–2 ms |
| Optical flow (belt zone) | ~5–10 ms |
| Drawing + display | ~2–3 ms |
| **Total** | **~70–115 ms → 9–14 FPS (CPU)** |

With a GPU (MPS on Apple Silicon or CUDA), inference drops to ~6 ms, reaching 30+ FPS.

### 7.2 Frame Resolution

The webcam is configured at **640 × 480**:

```python
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
```

This resolution was chosen because:
- YOLOv8 internally resizes to 640×640 anyway (letterboxing), so higher webcam resolutions add decode time without accuracy gain.
- 640×480 keeps the optical flow computation fast (fewer pixels in the sensor zone).
- The classical detector caps at 1000px on the longest side for the same reason.

### 7.3 Why These Frame Decisions

- **Temporal smoothing windows** (`deque(maxlen=6)`) average over the last 6 frames rather than 1, trading 0.3–0.5s of latency for stable speed readings. This was tuned experimentally — fewer frames caused jitter, more caused lag.
- **Confidence threshold = 0.35** balances detection recall and false positives. Lower values on a cluttered desk produced too many spurious boxes; higher values missed partially occluded objects.

---

## 8. Calibration & Measurement

### 8.1 Pixel-to-CM Conversion

All speed readings are converted from `pixels/second` to `cm/s` using:

```
speed_cm_s = (pixel_displacement / PIXELS_PER_CM) / elapsed_time
```

Default: `PIXELS_PER_CM = 15.0` (approximate estimate).

### 8.2 Interactive Ruler Calibration

Pressing `c` during the live feed activates the calibration tool:
1. User clicks two points on a physical ruler placed on the belt, known to be `10 cm` apart.
2. The Euclidean pixel distance between the two clicks is computed.
3. `PIXELS_PER_CM = pixel_distance / 10.0` is updated globally.

This corrects for camera distance, zoom, and angle — no hardcoded assumptions about the physical setup.

### 8.3 Object Speed Measurement

Each tracked object's speed is computed from a **6-frame sliding window**:

```python
px_dist = √((cx - old_x)² + (cy - old_y)²)
speed_cm_s = (px_dist / PIXELS_PER_CM) / elapsed_time
```

A **deadband** of 0.35 pixels/frame suppresses noise when objects are stationary (camera vibration, sub-pixel detector jitter).

---

## 9. Summary of All Functions Used

### Neural Network / Deep Learning Stack

| Component | Function / Library |
| :--- | :--- |
| Object Detection | YOLOv8n (Ultralytics) |
| Activation Function | SiLU (Swish) |
| Box Loss | CIoU (Complete IoU) |
| Classification Loss | Binary Cross-Entropy with Logits |
| Distribution Loss | DFL (Distribution Focal Loss) |
| NMS | Non-Maximum Suppression |
| Label Assignment | Task-Aligned Assigner (TAL) |
| Tracking | ByteTrack (Kalman + IoU, two-pass association) |
| Training Data | COCO (330K images, 80 classes, pretrained) |
| Optimizer (training) | SGD + Cosine Annealing + EMA |

### Classical Computer Vision Stack

| Component | Function / Library |
| :--- | :--- |
| Color Segmentation | LAB Chroma + HSV Saturation + Otsu |
| Morphology | Elliptical Close / Open kernels |
| Instance Separation | Distance Transform + Watershed |
| Feature Descriptor | 2D Hue-Saturation Histogram (288-D) |
| Matching Metric | Bhattacharyya Distance |
| Fallback Clustering | K-Means (K=2) |
| Belt Speed | Farneback Dense Optical Flow |
| Lighting Normalization | CLAHE |
| Calibration | Interactive 2-point Euclidean ruler |
