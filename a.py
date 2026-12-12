"""
Real-Time Drone Detection + Online Learning System (v3)
=========================================================
Changes over v2:
  - AutoAnnotator completely replaced with forward/backward KLT validation.
    The old approach (flow-predict → motion blob → HSV → fallback to raw prediction)
    would silently emit a synthetic label even when no visual evidence existed.
    The new approach requires temporal agreement between a forward track from
    the last confirmed detection and a backward track from the next confirmed
    detection — any frame whose forward/backward predictions disagree beyond
    a spatial tolerance is REJECTED (returned as None) instead of guessed.
  - "no_detection_streak" now only counts consecutive YOLO misses; optical-flow
    tracking frames no longer suppress the streak incorrectly.
  - YOLO is polled every frame (even during tracking) so the detector remains
    aware of re-detections that could close a gap for backward interpolation.
  - Auto-label confidence tag is separate from YOLO conf (no fake 0.9 values).
  - AUTO_CORRECT_NO_DETECTION_FRAMES raised to 3 so a single fluctuation does
    not immediately trigger annotation.
  - Unsafe fallback (final_bbox = candidate_bbox when all evidence is absent)
    removed; annotate() returns (None, reason) instead.

Flow:
  1. YOLO detects drone → KLT tracker initialised.
  2. On YOLO miss: forward-track from last anchor via KLT (frame-by-frame).
  3. On next confirmed YOLO detection after a gap: backward-track from new anchor.
  4. For each missed frame: compare forward and backward predictions.
     Agreement (IoU >= threshold OR centroid distance <= tolerance) → accept.
     Disagreement → reject frame (no label emitted).
  5. Accepted pseudo-labels accumulate in CORRECTION_BUFFER.
  6. When buffer is full → batch fine-tune (same pipeline as v2).
"""

import cv2
import numpy as np
import torch
from ultralytics import YOLO
import albumentations as A
from pathlib import Path
import tempfile
import shutil
import threading
import time
import json
import uuid
import warnings
import os

# Disable albumentations version check (it tries to reach the internet, fails, and spams warnings)
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"



# Suppress any remaining noisy-but-harmless warnings
warnings.filterwarnings("ignore", message="Error fetching version info")
warnings.filterwarnings("ignore", category=UserWarning, module="albumentations")

# ═══════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════
VIDEO_FILE = "2026-10-01 11-17-58.mp4"
MODEL_PATH = "best.pt"

REPLAY_DIR = Path("replay_buffer")          # persistent, survives restarts
CHECKPOINT_DIR = Path("checkpoints")
MAX_REPLAY_SAMPLES = 200                     # cap so disk doesn't grow forever
REPLAY_SAMPLES_PER_FINETUNE = 32              # replay samples used during AUTO fine-tune (10→6 corrections)
REPLAY_SAMPLES_FORCED = 64                    # replay samples used during FORCED/manual trigger (T key) — more replay = less forgetting with fewer new images
NEW_SAMPLE_AUGMENTS = 15                      # augmented variants of the NEW correction

# ⭐ PRIORITY 2: Don't train after every correction, batch them up
CORRECTIONS_BUFFER_SIZE = 10
                 # collect this many corrections before auto fine-tuning (was 10)
CORRECTION_BUFFER = []                        # accumulator for pending corrections

# ⭐ AUTO-CORRECT: if no drone detected for this many consecutive frames, auto-annotate
AUTO_CORRECT_NO_DETECTION_FRAMES = 3         # trigger after N YOLO misses (raised from 1; single miss may be noise)
AUTO_CORRECT_ENABLED = True                  # set False to disable auto-annotation entirely
AUTO_CORRECT_FALLBACK_TO_MANUAL = True       # if auto-annotation fails confidence gate, open manual UI

# ── Auto-annotator tunables (v3: forward/backward KLT validation) ──────────
FRAME_BUFFER_SIZE = 60          # keep more frames — backward tracking needs to look back across the full gap
AUTO_ANNO_MIN_CONFIDENCE = 0.30 # auto-label accepted only if anchor detection was >= this conf
AUTO_ANNO_MAX_GAP_FRAMES = 25   # max missed YOLO frames to attempt forward/backward validation
# Forward/backward agreement thresholds:
FWD_BWD_MAX_CENTROID_DIST_RATIO = 1.5  # centroid disagreement tolerance as multiple of bbox diagonal
FWD_BWD_MIN_IOU = 0.20                 # OR accept if forward/backward bbox IoU is >= this value
# Minimum KLT feature points required in each direction to trust the track
FWD_BWD_MIN_TRACK_POINTS = 4

FINETUNE_EPOCHS = 15                          # more epochs to train on small dataset
FINETUNE_LR = 0.0001                          
FINETUNE_BATCH_SIZE = 8                       
FREEZE_LAYERS = 2                             
CONFIDENCE_THRESHOLD = 0.3
SANITY_IOU_THRESHOLD = 0.15                   
SANITY_CHECK_FRAMES = 15                      
SANITY_CHECK_THRESHOLD_AVG_IOU = 0.12         
SANITY_CHECK_THRESHOLD_AVG_CONF = 0.10     
SANITY_CHECK_DETECTION_RATE = 0.60            

DISPLAY_W = 960
DISPLAY_H = 540

YOLO_CONF = 0.4
YOLO_IOU = 0.45
YOLO_SIZE = 512

MAX_CORNERS = 100
QUALITY_LEVEL = 0.01
MIN_DISTANCE = 3
DETECT_IDLE_EVERY = 3
MIN_POINTS_THRESHOLD = 5

LK_PARAMS = dict(
    winSize=(21, 21),
    maxLevel=3,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
)

REPLAY_DIR.mkdir(exist_ok=True)
CHECKPOINT_DIR.mkdir(exist_ok=True)


# ═══════════════════════════════════════════════════════════════
# OBB GEOMETRY HELPERS
# ═══════════════════════════════════════════════════════════════
def rotated_corners(cx, cy, w, h, angle_deg):
    """Return 4 corners (TL, TR, BR, BL) of a box centered at (cx,cy),
    size (w,h), rotated by angle_deg (degrees, clockwise in image coords)."""
    angle = np.radians(angle_deg)
    dx = w / 2.0
    dy = h / 2.0
    local_corners = np.array([
        [-dx, -dy], [dx, -dy], [dx, dy], [-dx, dy]
    ])
    rot = np.array([
        [np.cos(angle), -np.sin(angle)],
        [np.sin(angle),  np.cos(angle)]
    ])
    world = (rot @ local_corners.T).T + np.array([cx, cy])
    return world  # shape (4,2)


def corners_to_normalized_label(corners, img_w, img_h, class_id=0):
    """corners: (4,2) pixel coords -> YOLO-OBB label line (class + 8 normalized coords)."""
    flat = []
    for x, y in corners:
        flat.append(np.clip(x / img_w, 0.0, 1.0))
        flat.append(np.clip(y / img_h, 0.0, 1.0))
    return f"{class_id} " + " ".join(f"{v:.6f}" for v in flat)


def obb_to_axis_aligned_bbox(corners):
    xs = corners[:, 0]
    ys = corners[:, 1]
    return xs.min(), ys.min(), xs.max(), ys.max()


def iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


# ═══════════════════════════════════════════════════════════════
# REPLAY BUFFER (persistent across sessions, mitigates forgetting)
# ═══════════════════════════════════════════════════════════════
class ReplayBuffer:
    """Stores full-frame images + OBB labels for past corrections on disk."""
    def __init__(self, root: Path, max_samples=MAX_REPLAY_SAMPLES):
        self.root = root
        self.images_dir = root / "images"
        self.labels_dir = root / "labels"
        self.images_dir.mkdir(exist_ok=True, parents=True)
        self.labels_dir.mkdir(exist_ok=True, parents=True)
        self.max_samples = max_samples
        self.index_path = root / "index.json"
        self.entries = self._load_index()

    def _load_index(self):
        if self.index_path.exists():
            return json.loads(self.index_path.read_text())
        return []

    def _save_index(self):
        self.index_path.write_text(json.dumps(self.entries))

    def add(self, image_bgr, corners, class_id=0):
        sample_id = uuid.uuid4().hex[:12]
        img_path = self.images_dir / f"{sample_id}.jpg"
        lbl_path = self.labels_dir / f"{sample_id}.txt"
        h, w = image_bgr.shape[:2]
        cv2.imwrite(str(img_path), image_bgr)
        lbl_path.write_text(corners_to_normalized_label(corners, w, h, class_id) + "\n")
        self.entries.append(sample_id)
        # evict oldest if over cap
        while len(self.entries) > self.max_samples:
            old_id = self.entries.pop(0)
            (self.images_dir / f"{old_id}.jpg").unlink(missing_ok=True)
            (self.labels_dir / f"{old_id}.txt").unlink(missing_ok=True)
        self._save_index()
        return sample_id

    def sample(self, n):
        if not self.entries:
            return []
        n = min(n, len(self.entries))
        chosen = np.random.choice(self.entries, size=n, replace=False)
        out = []
        for sid in chosen:
            img_path = self.images_dir / f"{sid}.jpg"
            lbl_path = self.labels_dir / f"{sid}.txt"
            if img_path.exists() and lbl_path.exists():
                out.append((img_path, lbl_path))
        return out


# ═══════════════════════════════════════════════════════════════
# AUGMENTATION: paste corrected drone into full-frame context
# ═══════════════════════════════════════════════════════════════
class ContextAugmenter:
    """Takes a drone crop + its context frame and generates full-frame
    variants with the drone pasted at randomized scale/position, so the
    model keeps training on realistic 'small object in large frame' data
    instead of zoomed-in crops."""

    def __init__(self, out_size=512):
        self.out_size = out_size
        # ⭐ PRIORITY 5: Stronger augmentations for drone detection robustness
        self.photometric = A.Compose([
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=0.8),
            A.GaussNoise(p=0.4),
            A.MotionBlur(blur_limit=5, p=0.3),
            A.MedianBlur(blur_limit=3, p=0.2),
            A.Sharpen(alpha=(0.2, 0.5), lightness=(0.5, 1.0), p=0.3),
            A.CLAHE(p=0.2),
            A.RandomGamma(p=0.2),
        ])

    def generate(self, full_frame, corners, n_variants=8):
        """
        full_frame: original BGR frame the correction was drawn on
        corners: (4,2) pixel corners of the corrected drone in full_frame
        Returns list of (augmented_full_frame, corners_in_that_frame)
        """
        results = []
        x1, y1, x2, y2 = obb_to_axis_aligned_bbox(corners)
        x1, y1, x2, y2 = int(max(0, x1)), int(max(0, y1)), int(x2), int(y2)
        if x2 <= x1 or y2 <= y1:
            return results

        crop = full_frame[y1:y2, x1:x2].copy()
        if crop.size == 0:
            return results
        crop_h, crop_w = crop.shape[:2]
        frame_h, frame_w = full_frame.shape[:2]

        for _ in range(n_variants):
            try:
                scale = np.random.uniform(0.6, 1.4)
                new_w = max(4, int(crop_w * scale))
                new_h = max(4, int(crop_h * scale))
                resized_crop = cv2.resize(crop, (new_w, new_h))

                # random paste position (keep fully inside frame)
                max_px = max(1, frame_w - new_w)
                max_py = max(1, frame_h - new_h)
                px = np.random.randint(0, max_px)
                py = np.random.randint(0, max_py)

                # use a real background: the current full frame with the
                # original drone region blurred out, then paste the crop back
                base = full_frame.copy()
                base[y1:y2, x1:x2] = cv2.GaussianBlur(base[y1:y2, x1:x2], (25, 25), 0)

                aug_crop = self.photometric(image=resized_crop)["image"]
                # resize back to exact slot size in case augmentation changed dimensions
                if aug_crop.shape[:2] != (new_h, new_w):
                    aug_crop = cv2.resize(aug_crop, (new_w, new_h))
                base[py:py + new_h, px:px + new_w] = aug_crop

                # recompute corners: original corners were axis-aligned box
                # for this synthetic paste (rotation applied to the label mesh
                # is preserved from the ORIGINAL manual correction separately
                # for the direct/no-paste sample — pasted variants use the
                # scaled axis-aligned box for simplicity/robustness)
                new_corners = np.array([
                    [px, py], [px + new_w, py], [px + new_w, py + new_h], [px, py + new_h]
                ], dtype=np.float32)

                resized_base = cv2.resize(base, (self.out_size, self.out_size))
                sx = self.out_size / frame_w
                sy = self.out_size / frame_h
                scaled_corners = new_corners * np.array([sx, sy])

                results.append((resized_base, scaled_corners))
            except Exception as e:
                print(f"  [WARN] context augmentation failed: {str(e)[:80]}")
                continue

        return results


# ═══════════════════════════════════════════════════════════════
# YOLO DETECTOR (with safe fine-tune + rollback)
# ═══════════════════════════════════════════════════════════════
class YOLODetector:
    def __init__(self, model_path, conf=0.25, iou=0.45, img_size=640):
        self.model_path = model_path
        self.model = YOLO(model_path)
        self.conf = conf
        self.iou = iou
        self.img_size = img_size
        self.update_count = 0
        self.lock = threading.Lock()
        self.is_finetuning = False
        self._finetune_thread = None

        cuda_available = torch.cuda.is_available()
        if cuda_available:
            self.model.to("cuda")
            try:
                self.model.fuse()
            except Exception:
                pass

        self.class_names = self.model.names
        self.num_classes = len(self.class_names)
        self.is_obb = hasattr(self.model.model, "task") and self.model.model.task == "obb"

        print(f"[YOLO] Loaded {model_path} | classes={self.class_names} | obb={self.is_obb}")
        print(f"[YOLO] CUDA Available: {cuda_available}")

        self._checkpoint(tag="initial")

    # ------------------------------------------------------------
    def _checkpoint(self, tag=""):
        ts = int(time.time())
        path = CHECKPOINT_DIR / f"ckpt_{ts}_{tag}.pt"
        try:
            self.model.save(str(path))
        except Exception:
            shutil.copy(self.model_path, path)
        # keep only last 5 checkpoints
        ckpts = sorted(CHECKPOINT_DIR.glob("ckpt_*.pt"))
        for old in ckpts[:-5]:
            old.unlink(missing_ok=True)
        return path

    def rollback(self):
        ckpts = sorted(CHECKPOINT_DIR.glob("ckpt_*.pt"))
        if len(ckpts) < 2:
            print("[ROLLBACK] No earlier checkpoint available")
            return False
        prev = ckpts[-2]
        with self.lock:
            self.model = YOLO(str(prev))
            if torch.cuda.is_available():
                self.model.to("cuda")
        ckpts[-1].unlink(missing_ok=True)
        print(f"[ROLLBACK] Reverted to {prev.name}")
        return True

    # ------------------------------------------------------------
    def detect(self, frame):
        device = 0 if torch.cuda.is_available() else "cpu"
        with self.lock:
            model = self.model
        try:
            results = model.predict(frame, conf=self.conf, iou=self.iou,
                                     imgsz=self.img_size, device=device, verbose=False)[0]
        except Exception as e:
            print(f"[ERROR] inference failed: {str(e)[:100]}")
            results = model.predict(frame, conf=self.conf, iou=self.iou,
                                     imgsz=self.img_size, device="cpu", verbose=False)[0]

        detections = []
        if hasattr(results, "obb") and results.obb is not None and len(results.obb):
            boxes = results.obb.xyxyxyxy.cpu().numpy()
            confs = results.obb.conf.cpu().numpy()
            classes = results.obb.cls.cpu().numpy()
            for box, conf, cls in zip(boxes, confs, classes):
                xs, ys = box[:, 0], box[:, 1]
                x_min, x_max = xs.min(), xs.max()
                y_min, y_max = ys.min(), ys.max()
                detections.append([x_min, y_min, x_max - x_min, y_max - y_min, conf, cls])
        elif hasattr(results, "boxes") and results.boxes is not None and len(results.boxes):
            boxes = results.boxes.xywh.cpu().numpy()
            confs = results.boxes.conf.cpu().numpy()
            classes = results.boxes.cls.cpu().numpy()
            for box, conf, cls in zip(boxes, confs, classes):
                cx, cy, w, h = box
                detections.append([cx - w / 2, cy - h / 2, w, h, conf, cls])
        return detections

    # ------------------------------------------------------------
    def finetune_on_correction_async(self, frame, corners, on_done=None):
        """Kick off fine-tuning in a background thread so the UI doesn't block."""
        if self.is_finetuning:
            print("[LEARNING] A fine-tune is already running, skipping this one")
            return
        self.is_finetuning = True
        t = threading.Thread(target=self._finetune_worker, args=(frame.copy(), corners.copy(), on_done), daemon=False)
        t.start()
        self._finetune_thread = t

    def _finetune_worker(self, frame, corners, on_done):
        try:
            success = self._finetune_on_correction(frame, corners)
        except Exception as e:
            print(f"[LEARNING] worker crashed: {e}")
            success = False
        self.is_finetuning = False
        if on_done:
            on_done(success)

    def _finetune_on_correction(self, frame, corners):
        print("\n[LEARNING] Starting fine-tune on user correction...")
        replay = ReplayBuffer(REPLAY_DIR)
        augmenter = ContextAugmenter(out_size=self.img_size)

        # 1) store the raw correction in the replay buffer BEFORE augmenting,
        #    so future fine-tunes can draw on it too
        replay.add(frame, corners, class_id=0)

        # 2) build the new-sample training set (full-frame context pastes)
        new_variants = augmenter.generate(frame, corners, n_variants=NEW_SAMPLE_AUGMENTS)
        # always include one un-augmented, exact full frame + real corners
        h, w = frame.shape[:2]
        scale_x, scale_y = self.img_size / w, self.img_size / h
        exact_frame = cv2.resize(frame, (self.img_size, self.img_size))
        exact_corners = corners * np.array([scale_x, scale_y])
        new_variants.append((exact_frame, exact_corners))

        if not new_variants:
            print("  [ERROR] no variants generated, aborting fine-tune")
            return False

        # 3) pull past corrections from replay buffer for rehearsal
        replay_samples = replay.sample(REPLAY_SAMPLES_PER_FINETUNE)

        temp_dir = Path(tempfile.mkdtemp(prefix="drone_learning_"))
        images_dir = temp_dir / "images" / "train"
        labels_dir = temp_dir / "labels" / "train"
        images_dir.mkdir(parents=True)
        labels_dir.mkdir(parents=True)

        count = 0
        for img, crns in new_variants:
            name = f"new_{count:03d}"
            cv2.imwrite(str(images_dir / f"{name}.jpg"), img)
            ih, iw = img.shape[:2]
            (labels_dir / f"{name}.txt").write_text(
                corners_to_normalized_label(crns, iw, ih, class_id=0) + "\n")
            count += 1

        for img_path, lbl_path in replay_samples:
            name = f"replay_{count:03d}"
            shutil.copy(img_path, images_dir / f"{name}.jpg")
            shutil.copy(lbl_path, labels_dir / f"{name}.txt")
            count += 1

        print(f"  Training set: {len(new_variants)} new + {len(replay_samples)} replayed = {count} samples")

        yaml_path = temp_dir / "data.yaml"
        names_list = [self.class_names[i] for i in range(self.num_classes)]
        yaml_path.write_text(
            f"path: {temp_dir}\n"
            f"train: images/train\n"
            f"val: images/train\n"
            f"nc: {self.num_classes}\n"
            f"names: {names_list}\n"
        )

        # checkpoint current good weights before touching anything
        pre_ckpt = self._checkpoint(tag="pre_finetune")

        # fine-tune a working copy so a bad run never corrupts the live model
        working_model = YOLO(str(pre_ckpt))
        if torch.cuda.is_available():
            working_model.to("cuda")

        t0 = time.time()
        train_results = None
        try:
            train_results = working_model.train(
                data=str(yaml_path),
                epochs=FINETUNE_EPOCHS,
                imgsz=self.img_size,
                batch=FINETUNE_BATCH_SIZE,
                lr0=FINETUNE_LR,
                freeze=FREEZE_LAYERS,
                device=0 if torch.cuda.is_available() else "cpu",
                verbose=False,
                patience=3,
                save=True,         
                workers=0,          
            )
        except Exception as e:
            print(f"  [ERROR] training call failed: {e}")
            shutil.rmtree(temp_dir, ignore_errors=True)
            return False

        print(f"  Fine-tune finished in {time.time()-t0:.1f}s")

        # Load the best checkpoint (early stopping may have stopped before the final epoch)
        try:
            if train_results is not None:
                best_pt = Path(train_results.save_dir) / "weights" / "best.pt"
                if best_pt.exists():
                    working_model = YOLO(str(best_pt))
                    if torch.cuda.is_available():
                        working_model.to("cuda")
                    print(f"  Loaded best weights from {best_pt}")
        except Exception as e:
            print(f"  [WARN] Could not load best.pt, using final model state: {e}")

        shutil.rmtree(temp_dir, ignore_errors=True)

        # sanity check: does the new model still find the corrected box,
        # roughly where the user drew it?
        if not self._sanity_check(working_model, frame, corners):
            print("  [SANITY] New weights FAILED sanity check -> discarding, keeping old model")
            return False

        with self.lock:
            self.model = working_model
        self.update_count += 1
        self._checkpoint(tag=f"update_{self.update_count}")

        # Overwrite the original model file so the next run loads the improved weights
        try:
            working_model.save(self.model_path)
            print(f"  [SAVE] Finetuned model saved → {self.model_path}")
        except Exception as e:
            print(f"  [WARN] Could not overwrite {self.model_path}: {e}")

        print(f"  [SANITY] Passed. Model updated (total updates: {self.update_count})")
        return True

    def _sanity_check(self, model, frame, corners):
        target_box = obb_to_axis_aligned_bbox(corners)
        device = 0 if torch.cuda.is_available() else "cpu"
        
        # For now, validate on the single frame (we can't easily grab more without video handle)
        # But we'll be lenient with thresholds and check detection consistency
        ious = []
        confidences = []
        detections_found = 0
        
        try:
            results = model.predict(frame, conf=0.05, iou=self.iou,
                                     imgsz=self.img_size, device=device, verbose=False)[0]
        except Exception:
            return False

        if hasattr(results, "obb") and results.obb is not None and len(results.obb):
            boxes = results.obb.xyxyxyxy.cpu().numpy()
            confs = results.obb.conf.cpu().numpy()
            for box, conf in zip(boxes, confs):
                xs, ys = box[:, 0], box[:, 1]
                cand = (xs.min(), ys.min(), xs.max(), ys.max())
                iou_val = iou_xyxy(target_box, cand)
                ious.append(iou_val)
                confidences.append(float(conf))
                detections_found += 1
                
        elif hasattr(results, "boxes") and results.boxes is not None and len(results.boxes):
            confs = results.boxes.conf.cpu().numpy()
            for conf, xyxy in zip(confs, results.boxes.xyxy.cpu().numpy()):
                iou_val = iou_xyxy(target_box, tuple(xyxy))
                ious.append(iou_val)
                confidences.append(float(conf))
                detections_found += 1

        has_any_detection = detections_found > 0
        avg_iou = np.mean(ious) if ious else 0.0
        avg_conf = np.mean(confidences) if confidences else 0.0
        best_iou = max(ious) if ious else 0.0
        
        print(f"  [SANITY] detections={detections_found} | best_iou={best_iou:.3f} | "
              f"avg_iou={avg_iou:.3f} | avg_conf={avg_conf:.3f}")
        
        # Pass if: found detection AND (best IoU reasonable OR average IoU + conf acceptable)
        passes = (
            has_any_detection and
            (best_iou >= 0.10 or (avg_iou >= 0.08 and avg_conf >= 0.08))
        )
        
        print(f"  [SANITY] Result: {'PASS ✓' if passes else 'FAIL ✗'}")
        return passes

    # ⭐ PRIORITY 2: New method - batch fine-tuning on multiple corrections
    def finetune_on_corrections_batch_async(self, corrections_batch, on_done=None, replay_count=None):
        """Kick off batch fine-tuning on multiple corrections in a background thread.
        
        replay_count: how many replay samples to mix in. Defaults to REPLAY_SAMPLES_PER_FINETUNE.
                      Pass REPLAY_SAMPLES_FORCED for manual/T-key triggers to compensate for fewer new images.
        """
        if self.is_finetuning:
            print("[LEARNING] A fine-tune is already running, skipping batch")
            return
        if replay_count is None:
            replay_count = REPLAY_SAMPLES_PER_FINETUNE
        self.is_finetuning = True
        t = threading.Thread(
            target=self._finetune_batch_worker, 
            args=(corrections_batch.copy(), on_done, replay_count), 
            daemon=False
        )
        t.start()
        self._finetune_thread = t

    def _finetune_batch_worker(self, corrections_batch, on_done, replay_count=REPLAY_SAMPLES_PER_FINETUNE):
        try:
            success, train_results = self._finetune_on_corrections_batch(corrections_batch, replay_count=replay_count)
        except Exception as e:
            print(f"[LEARNING] batch worker crashed: {e}")
            success, train_results = False, None
        self.is_finetuning = False
        if on_done:
            on_done(success, train_results)

    def _finetune_on_corrections_batch(self, corrections_batch, replay_count=None):
        
        if replay_count is None:
            replay_count = REPLAY_SAMPLES_PER_FINETUNE
        print(f"\n[LEARNING] Starting batch fine-tune on {len(corrections_batch)} corrections (replay={replay_count})...")
        replay = ReplayBuffer(REPLAY_DIR)
        augmenter = ContextAugmenter(out_size=self.img_size)

        temp_dir = Path(tempfile.mkdtemp(prefix="drone_learning_batch_"))
        images_dir = temp_dir / "images" / "train"
        labels_dir = temp_dir / "labels" / "train"
        images_dir.mkdir(parents=True)
        labels_dir.mkdir(parents=True)

        count = 0
        
        # 1) Add all new corrections (with augmentation)
        print(f"  Augmenting {len(corrections_batch)} new corrections...")
        for corr_idx, (frame, corners) in enumerate(corrections_batch):
            # Store raw correction in replay buffer for future use
            replay.add(frame, corners, class_id=0)
            
            # Generate augmented variants
            new_variants = augmenter.generate(frame, corners, n_variants=NEW_SAMPLE_AUGMENTS)
            # Always include the exact frame + corners
            h, w = frame.shape[:2]
            scale_x, scale_y = self.img_size / w, self.img_size / h
            exact_frame = cv2.resize(frame, (self.img_size, self.img_size))
            exact_corners = corners * np.array([scale_x, scale_y])
            new_variants.append((exact_frame, exact_corners))
            
            for var_idx, (img, crns) in enumerate(new_variants):
                name = f"new_c{corr_idx:02d}_v{var_idx:02d}"
                cv2.imwrite(str(images_dir / f"{name}.jpg"), img)
                ih, iw = img.shape[:2]
                (labels_dir / f"{name}.txt").write_text(
                    corners_to_normalized_label(crns, iw, ih, class_id=0) + "\n")
                count += 1

        # 2) Add replay samples for rehearsal (larger now due to Priority 4)
        print(f"  Adding {replay_count} replay samples for rehearsal...")
        replay_samples = replay.sample(replay_count)
        for replay_idx, (img_path, lbl_path) in enumerate(replay_samples):
            name = f"replay_{replay_idx:02d}"
            shutil.copy(img_path, images_dir / f"{name}.jpg")
            shutil.copy(lbl_path, labels_dir / f"{name}.txt")
            count += 1

        print(f"  Total training set: {count} samples")

        yaml_path = temp_dir / "data.yaml"
        names_list = [self.class_names[i] for i in range(self.num_classes)]
        yaml_path.write_text(
            f"path: {temp_dir}\n"
            f"train: images/train\n"
            f"val: images/train\n"
            f"nc: {self.num_classes}\n"
            f"names: {names_list}\n"
        )

        # Checkpoint current good weights
        pre_ckpt = self._checkpoint(tag="pre_finetune")

        # Fine-tune working copy
        working_model = YOLO(str(pre_ckpt))
        if torch.cuda.is_available():
            working_model.to("cuda")

        t0 = time.time()
        train_results = None
        try:
            train_results = working_model.train(
                data=str(yaml_path),
                epochs=FINETUNE_EPOCHS,
                imgsz=self.img_size,
                batch=FINETUNE_BATCH_SIZE,
                lr0=FINETUNE_LR,  # Priority 3: lower learning rate
                freeze=FREEZE_LAYERS,  # Priority 4: fewer frozen layers
                device=0 if torch.cuda.is_available() else "cpu",
                verbose=False,
                patience=3,
                save=True,          # must be True so early-stopping can write best.pt
                workers=0,          # Windows multiprocessing overhead is high; 0 prevents freezing
            )
        except Exception as e:
            print(f"  [ERROR] training failed: {e}")
            shutil.rmtree(temp_dir, ignore_errors=True)
            return False, None

        print(f"  Fine-tune finished in {time.time()-t0:.1f}s")

        # Load the best checkpoint (early stopping may have stopped before the final epoch)
        try:
            if train_results is not None:
                best_pt = Path(train_results.save_dir) / "weights" / "best.pt"
                if best_pt.exists():
                    working_model = YOLO(str(best_pt))
                    if torch.cuda.is_available():
                        working_model.to("cuda")
                    print(f"  Loaded best weights from {best_pt}")
        except Exception as e:
            print(f"  [WARN] Could not load best.pt, using final model state: {e}")

        shutil.rmtree(temp_dir, ignore_errors=True)

        # Sanity check: validate on first correction in batch (representative)
        if not self._sanity_check(working_model, corrections_batch[0][0], corrections_batch[0][1]):
            print("  [SANITY] Batch FAILED sanity check → discarding")
            return False, None

        with self.lock:
            self.model = working_model
        self.update_count += 1
        self._checkpoint(tag=f"update_{self.update_count}")

        # Overwrite the original model file so the next run loads the improved weights
        try:
            working_model.save(self.model_path)
            print(f"  [SAVE] Finetuned model saved → {self.model_path}")
        except Exception as e:
            print(f"  [WARN] Could not overwrite {self.model_path}: {e}")

        print(f"  [SANITY] Passed ✓. Model updated (total updates: {self.update_count})")
        return True, train_results


# ═══════════════════════════════════════════════════════════════
# OPTICAL FLOW TRACKER (unchanged logic, trimmed)
# ═══════════════════════════════════════════════════════════════
class OpticalFlowTracker:
    def __init__(self, max_corners=50, quality_level=0.3, min_distance=7):
        self.max_corners = max_corners
        self.quality_level = quality_level
        self.min_distance = min_distance
        self.points = None
        self.prev_gray = None
        self.bbox = None
        self.confidence = 0.0

    def init(self, frame, bbox, confidence=0.0):
        x, y, w, h = map(int, bbox)
        self.bbox = (x, y, w, h)
        self.confidence = confidence
        gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        mask = np.zeros_like(gray)
        mask[y:y+h, x:x+w] = 255
        self.points = cv2.goodFeaturesToTrack(
            gray, mask=mask, maxCorners=self.max_corners,
            qualityLevel=self.quality_level, minDistance=self.min_distance,
            blockSize=3, useHarrisDetector=False, k=0.04
        )
        self.prev_gray = gray
        return self.points is not None and len(self.points) > 0

    def update(self, frame):
        if self.points is None or len(self.points) == 0:
            return False, None
        gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        new_points, status, _ = cv2.calcOpticalFlowPyrLK(self.prev_gray, gray, self.points, None, **LK_PARAMS)
        if new_points is None or status is None:
            return False, None
        good_new = new_points[status == 1]
        good_old = self.points[status == 1]
        if len(good_new) == 0:
            return False, None

        p0 = good_old.reshape(-1, 1, 2)
        p1 = good_new.reshape(-1, 1, 2)
        p0_back, back_status, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev_gray, p1, None, **LK_PARAMS)
        if p0_back is not None and back_status is not None:
            fb_error = np.linalg.norm(p0 - p0_back, axis=2).reshape(-1)
            back_ok = back_status.reshape(-1) == 1
            mask = back_ok & (fb_error < 1.0)
            good_new, good_old = good_new[mask], good_old[mask]

        if len(good_new) < MIN_POINTS_THRESHOLD:
            return False, None

        xs, ys = good_new[:, 0], good_new[:, 1]
        x_min, x_max = np.percentile(xs, [10, 90])
        y_min, y_max = np.percentile(ys, [10, 90])
        pad = 20
        x, y = max(0, int(x_min) - pad), max(0, int(y_min) - pad)
        w, h = int(x_max - x_min) + 2*pad, int(y_max - y_min) + 2*pad

        self.bbox = (x, y, w, h)
        self.points = good_new.reshape(-1, 1, 2)
        self.prev_gray = gray
        return True, self.bbox

    def get_points(self):
        return self.points

    def get_confidence(self):
        return self.confidence


# ═══════════════════════════════════════════════════════════════
# DRAWING HELPERS
# ═══════════════════════════════════════════════════════════════
def draw_detections(frame, detections, names):
    s = frame.shape[0] / 540.0
    for det in detections:
        x, y, w, h, conf, cls = det
        x, y, w, h = int(x), int(y), int(w), int(h)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 255), max(1, int(2*s)))
        label = names.get(int(cls), str(int(cls))) if isinstance(names, dict) else str(int(cls))
        cv2.putText(frame, f"{label} {conf:.2f}", (x, int(y-5*s)), cv2.FONT_HERSHEY_SIMPLEX, 0.5*s, (0, 255, 255), max(1, int(1*s)))


def draw_track(frame, bbox, points, confidence=0.0):
    s = frame.shape[0] / 540.0
    x, y, w, h = map(int, bbox)
    cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), max(1, int(3*s)))
    cv2.putText(frame, f"{confidence:.2f}", (int(x+w+5*s), int(y+15*s)), cv2.FONT_HERSHEY_SIMPLEX, 0.6*s, (0, 255, 0), max(1, int(2*s)))
    if points is not None:
        for p in points:
            px, py = p.ravel()
            cv2.circle(frame, (int(px), int(py)), max(1, int(3*s)), (0, 255, 0), -1)
    cv2.circle(frame, (int(x + w//2), int(y + h//2)), max(1, int(5*s)), (0, 255, 0), -1)


# ═══════════════════════════════════════════════════════════════
# MANUAL CORRECTION UI (real rotation support via [ / ])
# ═══════════════════════════════════════════════════════════════
class ManualCorrectionUI:
    def __init__(self, frame):
        self.frame = frame.copy()
        self.drawing = False
        self.start_point = None
        self.end_point = None
        self.box = None       # [cx, cy, w, h, angle_deg]

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start_point = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and self.drawing:
            self.end_point = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            self.drawing = False
            self.end_point = (x, y)
            x1, y1 = self.start_point
            x2, y2 = self.end_point
            x1, x2 = min(x1, x2), max(x1, x2)
            y1, y2 = min(y1, y2), max(y1, y2)
            cx, cy = (x1+x2)/2.0, (y1+y2)/2.0
            self.box = [cx, cy, x2-x1, y2-y1, 0.0]

    def show_and_get_corners(self):
        win = "Draw box on drone | [ ] rotate | ENTER confirm | ESC cancel"
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(win, 960, 540)
        cv2.setMouseCallback(win, self.mouse_callback)

        s = self.frame.shape[0] / 540.0

        while True:
            disp = self.frame.copy()
            if self.box:
                cx, cy, w, h, angle = self.box
                corners = rotated_corners(cx, cy, w, h, angle)
                pts = corners.astype(int).reshape(-1, 1, 2)
                cv2.polylines(disp, [pts], True, (0, 0, 255), max(1, int(2*s)))
                cv2.circle(disp, (int(cx), int(cy)), max(1, int(4*s)), (0, 255, 0), -1)
                cv2.putText(disp, f"angle={angle:.0f} deg", (int(10*s), int(30*s)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6*s, (0, 255, 0), max(1, int(2*s)))
            else:
                cv2.putText(disp, "Draw box on the missed drone", (int(10*s), int(30*s)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7*s, (0, 255, 0), max(1, int(2*s)))

            cv2.imshow(win, disp)
            key = cv2.waitKey(1) & 0xFF
            if key == 13:  # ENTER
                cv2.destroyWindow(win)
                if not self.box:
                    return None
                cx, cy, w, h, angle = self.box
                return rotated_corners(cx, cy, w, h, angle)
            elif key == 27:  # ESC
                cv2.destroyWindow(win)
                return None
            elif key == ord('['):
                if self.box:
                    self.box[4] -= 5.0
            elif key == ord(']'):
                if self.box:
                    self.box[4] += 5.0


# ═══════════════════════════════════════════════════════════════
# SESSION STATISTICS TRACKER
# ═══════════════════════════════════════════════════════════════
class SessionStats:
    """Collects metrics throughout the session and prints a summary at exit."""

    def __init__(self):
        self.start_time = time.time()

        # Detection
        self.total_detect_calls = 0          # how many times YOLO.detect() was called
        self.total_detections = 0            # total objects found across all calls
        self.missed_before = 0               # frames where YOLO found nothing (before first update)
        self.missed_after = 0                # frames where YOLO found nothing (after first update)
        self.first_update_happened = False
        self.conf_samples = []               # per-detection confidence values

        # Tracking / FPS
        self.frame_times = []               # wall-clock time per frame (for FPS)

        # Learning
        self.corrections_made = 0
        self.successful_updates = 0
        self.failed_updates = 0
        self.best_map50 = None              # best mAP@50 seen across all finetune runs
        self.best_precision = None
        self.best_recall = None

    # ── called from main loop ──────────────────────────────────
    def record_frame(self, t_frame):
        self.frame_times.append(t_frame)
        if len(self.frame_times) > 300:     # keep rolling window
            self.frame_times.pop(0)

    def record_detection(self, detections, model_updated):
        self.total_detect_calls += 1
        if detections:
            self.total_detections += len(detections)
            for det in detections:
                self.conf_samples.append(float(det[4]))
        else:
            if model_updated:
                self.missed_after += 1
            else:
                self.missed_before += 1

    def record_update(self, success, train_results=None):
        if success:
            self.successful_updates += 1
            self.first_update_happened = True
            # pull mAP / P / R from the YOLO results object if available
            if train_results is not None:
                try:
                    box = train_results.results_dict
                    m50  = box.get("metrics/mAP50(B)",   box.get("metrics/mAP50",   None))
                    prec = box.get("metrics/precision(B)", box.get("metrics/precision", None))
                    rec  = box.get("metrics/recall(B)",   box.get("metrics/recall",   None))
                    if m50  is not None and (self.best_map50    is None or m50  > self.best_map50):
                        self.best_map50    = float(m50)
                    if prec is not None and (self.best_precision is None or prec > self.best_precision):
                        self.best_precision = float(prec)
                    if rec  is not None and (self.best_recall    is None or rec  > self.best_recall):
                        self.best_recall    = float(rec)
                except Exception:
                    pass
        else:
            self.failed_updates += 1

    # ── final report ──────────────────────────────────────────
    def print_report(self):
        elapsed = time.time() - self.start_time
        avg_fps = (len(self.frame_times) / sum(self.frame_times)
                   if self.frame_times else 0.0)
        avg_conf = (float(np.mean(self.conf_samples))
                    if self.conf_samples else 0.0)
        det_rate = (self.total_detections / self.total_detect_calls
                    if self.total_detect_calls else 0.0)

        sep = "═" * 52
        print(f"\n{sep}")
        print("  SESSION REPORT")
        print(sep)
        print(f"  Session duration        : {elapsed/60:.1f} min")
        print(f"  Total frames processed  : {sum(1 for _ in self.frame_times):,}  "
              f"(approx — rolling window)")
        print(f"  Real-time FPS           : {avg_fps:.1f}")
        print(sep)
        print("  DETECTION QUALITY")
        print(sep)
        if self.best_map50 is not None:
            print(f"  mAP@50 (best finetune)  : {self.best_map50:.3f}")
        else:
            print(f"  mAP@50 (best finetune)  : N/A  (no successful updates yet)")
        if self.best_precision is not None:
            print(f"  Precision (best)        : {self.best_precision:.3f}")
        else:
            print(f"  Precision (best)        : N/A")
        if self.best_recall is not None:
            print(f"  Recall    (best)        : {self.best_recall:.3f}")
        else:
            print(f"  Recall    (best)        : N/A")
        print(f"  Avg detection confidence: {avg_conf:.3f}")
        print(f"  Avg detections/YOLO call: {det_rate:.2f}")
        print(sep)
        print("  MISSED DETECTIONS")
        print(sep)
        print(f"  Before first update     : {self.missed_before}")
        print(f"  After  first update     : {self.missed_after}")
        delta = self.missed_before - self.missed_after
        if self.first_update_happened and self.missed_before > 0:
            pct = delta / self.missed_before * 100
            print(f"  Improvement             : {delta:+d}  ({pct:+.1f}%)")
        print(sep)
        print("  LEARNING")
        print(sep)
        print(f"  User corrections made   : {self.corrections_made}")
        print(f"  Successful model updates: {self.successful_updates}")
        print(f"  Rejected updates        : {self.failed_updates}")
        print(f"  Replay buffer size      : {len(ReplayBuffer(REPLAY_DIR).entries)}")
        print(sep + "\n")


# ═══════════════════════════════════════════════════════════════
# BATCH TRAINING CALLBACK
# ═══════════════════════════════════════════════════════════════
# Populated in main() so the callback can reach the stats object
_session_stats: "SessionStats | None" = None

def _on_batch_done(success, train_results=None):
    tag = "✓ ACCEPTED" if success else "✗ REJECTED"
    print(f"[BATCH TRAINING] Result: {tag}\n")
    if _session_stats is not None:
        _session_stats.record_update(success, train_results)


# ═══════════════════════════════════════════════════════════════
# END-OF-SESSION ANNOTATION REVIEW
# ═══════════════════════════════════════════════════════════════
def show_annotation_review(all_annotations):
    """
    Slideshow of every auto/manual annotation made during the session.
    Each entry: {"frame": ndarray, "corners": (4,2), "source": str, "index": int}

    Layout:
      ┌─────────────────────────────────┬──────────┐
      │                                 │          │
      │        Main annotated frame     │  Zoomed  │
      │                                 │  inset   │
      ├─────────────────────────────────┴──────────┤
      │  Thumbnail strip                           │
      └────────────────────────────────────────────┘

    Controls:
      LEFT / A        — previous annotation
      RIGHT / D / SPC — next annotation
      S               — toggle auto-slideshow (1 s per frame)
      ESC / Q         — close
    """
    if not all_annotations:
        print("[REVIEW] No annotations to show.")
        return

    total = len(all_annotations)
    print(f"\n[REVIEW] Showing {total} annotation(s).")
    print("[REVIEW] ← → / A D to navigate | S = slideshow | ESC = close\n")

    WIN_W, WIN_H = DISPLAY_W, DISPLAY_H + 100   # extra height for thumbnail strip
    INSET_W, INSET_H = 200, 200                 # zoomed inset size
    THUMB_H = 80                                # thumbnail strip height
    THUMB_W = max(40, WIN_W // max(1, min(total, 20)))  # up to 20 thumbs visible

    win = "Annotation Review  |  A/D navigate  |  S slideshow  |  ESC close"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, WIN_W, WIN_H)

    # Pre-build thumbnails (small crops around each annotation)
    def make_thumb(entry, size=(THUMB_W, THUMB_H), highlight=False):
        try:
            frm = entry["frame"].copy()
            corners = entry["corners"]
            source  = entry["source"]
            color = (0, 200, 255) if source == "auto" else (0, 255, 80)
            pts = corners.astype(int).reshape(-1, 1, 2)
            cv2.polylines(frm, [pts], True, color, 2)
            x1, y1, x2, y2 = obb_to_axis_aligned_bbox(corners)
            # Crop region centred on the bbox with 2x padding
            pad = max(20, max(x2 - x1, y2 - y1))
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
            H, W = frm.shape[:2]
            rx1 = max(0, min(W - 1, cx - int(pad)))
            ry1 = max(0, min(H - 1, cy - int(pad)))
            rx2 = max(rx1 + 1, min(W, cx + int(pad)))
            ry2 = max(ry1 + 1, min(H, cy + int(pad)))
            crop = frm[ry1:ry2, rx1:rx2]
            if crop.shape[0] < 1 or crop.shape[1] < 1:
                crop = frm
        except Exception:
            crop = entry["frame"].copy()
        thumb = cv2.resize(crop, size)
        if highlight:
            cv2.rectangle(thumb, (0, 0), (size[0]-1, size[1]-1), (255, 255, 0), 3)
        return thumb

    slideshow = False
    idx = 0

    while True:
        entry = all_annotations[idx]
        frm    = entry["frame"].copy()
        corners = entry["corners"]
        source  = entry["source"]
        anno_i  = entry["index"]

        # ── colour by source ─────────────────────────────────────────
        color = (0, 200, 255) if source == "auto" else (0, 255, 80)
        # manual-fallback gets a different shade
        if source == "manual-fallback":
            color = (80, 80, 255)

        s = frm.shape[0] / 540.0
        # ── draw OBB with filled corners ─────────────────────────────
        pts = corners.astype(int).reshape(-1, 1, 2)
        cv2.polylines(frm, [pts], True, color, max(1, int(2*s)))
        for cx_c, cy_c in corners.astype(int):
            cv2.circle(frm, (cx_c, cy_c), max(1, int(5*s)), color, -1)

        # ── semi-transparent label badge ─────────────────────────────
        x1, y1, x2, y2 = obb_to_axis_aligned_bbox(corners)
        source_tag = {"auto": "AUTO", "manual": "MANUAL", "manual-fallback": "FALLBACK"}.get(source, source.upper())
        label = f"#{anno_i}  drone  [{source_tag}]"
        font, fscale, fthick = cv2.FONT_HERSHEY_SIMPLEX, 0.6 * s, max(1, int(2 * s))
        (tw, th), baseline = cv2.getTextSize(label, font, fscale, fthick)
        lx = max(0, int(x1))
        ly = max(th + baseline + int(6*s), int(y1) - int(4*s))
        overlay = frm.copy()
        cv2.rectangle(overlay, (lx, ly - th - baseline - int(4*s)), (lx + tw + int(8*s), ly + int(2*s)), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.55, frm, 0.45, 0, frm)
        cv2.putText(frm, label, (lx + int(4*s), ly - baseline), font, fscale, color, fthick)

        # ── draw a crosshair at the centre of the bbox ───────────────
        bbox_cx = int((x1 + x2) / 2)
        bbox_cy = int((y1 + y2) / 2)
        cv2.drawMarker(frm, (bbox_cx, bbox_cy), color,
                       cv2.MARKER_CROSS, max(1, int(14*s)), max(1, int(2*s)), cv2.LINE_AA)

        # ── zoomed inset (top-right corner) ──────────────────────────
        scaled_inset_w = max(1, int(INSET_W * s))
        scaled_inset_h = max(1, int(INSET_H * s))
        pad_zoom = max(30, max(x2 - x1, y2 - y1) * 2)
        H_f, W_f = frm.shape[:2]
        zx1 = max(0, min(W_f - 1, int(bbox_cx - pad_zoom)))
        zy1 = max(0, min(H_f - 1, int(bbox_cy - pad_zoom)))
        zx2 = max(zx1 + 1, min(W_f, int(bbox_cx + pad_zoom)))
        zy2 = max(zy1 + 1, min(H_f, int(bbox_cy + pad_zoom)))
        zoom_crop = frm[zy1:zy2, zx1:zx2]
        if zoom_crop.shape[0] > 0 and zoom_crop.shape[1] > 0:
            inset = cv2.resize(zoom_crop, (scaled_inset_w, scaled_inset_h), interpolation=cv2.INTER_LINEAR)
            # border
            cv2.rectangle(inset, (0, 0), (scaled_inset_w-1, scaled_inset_h-1), color, max(1, int(3*s)))
            cv2.putText(inset, "ZOOM", (int(4*s), int(18*s)), cv2.FONT_HERSHEY_SIMPLEX, 0.5*s, color, max(1, int(1*s)))
            # paste into top-right of frame
            ix = W_f - scaled_inset_w - int(4*s)
            iy = int(4*s)
            frm[iy:iy+scaled_inset_h, ix:ix+scaled_inset_w] = inset

        # ── resize main frame to fit canvas ──────────────────────────
        main_disp = cv2.resize(frm, (WIN_W, WIN_H - THUMB_H))

        # ── slideshow indicator ───────────────────────────────────────
        if slideshow:
            cv2.putText(main_disp, "▶ SLIDESHOW", (WIN_W - 160, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

        # ── navigation bar ────────────────────────────────────────────
        bar_y = WIN_H - THUMB_H - 22
        nav = (f"  {idx + 1} / {total}   |   A/← prev   D/→/SPACE next   "
               f"S slideshow   ESC close  ")
        cv2.putText(main_disp, nav, (8, main_disp.shape[0] - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)

        # ── thumbnail strip ───────────────────────────────────────────
        strip = np.zeros((THUMB_H, WIN_W, 3), dtype=np.uint8)
        # Show up to 20 thumbnails, centred on current idx
        half = WIN_W // (2 * THUMB_W)
        t_start = max(0, idx - half)
        t_end   = min(total, t_start + WIN_W // THUMB_W)
        tx = 0
        for ti in range(t_start, t_end):
            thumb = make_thumb(all_annotations[ti],
                               size=(THUMB_W, THUMB_H),
                               highlight=(ti == idx))
            strip[:, tx:tx + THUMB_W] = thumb
            # index number below thumb
            cv2.putText(strip, str(all_annotations[ti]["index"]),
                        (tx + 2, THUMB_H - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 200), 1)
            tx += THUMB_W
            if tx >= WIN_W:
                break

        # ── composite final display ───────────────────────────────────
        canvas = np.vstack([main_disp, strip])
        cv2.imshow(win, canvas)

        wait_ms = 1000 if slideshow else 0
        key = cv2.waitKey(wait_ms) & 0xFF

        if key in (27, ord('q'), ord('Q')):           # ESC / Q → exit
            break
        elif key in (83, ord('d'), ord('D'), 32):      # RIGHT / D / SPACE → next
            idx = (idx + 1) % total
        elif key in (81, ord('a'), ord('A')):           # LEFT / A → previous
            idx = (idx - 1) % total
        elif key in (ord('s'), ord('S')):               # S → toggle slideshow
            slideshow = not slideshow
            print(f"[REVIEW] Slideshow {'ON' if slideshow else 'OFF'}")
        elif slideshow and key == 255:                  # timeout (no key in slideshow)
            idx = (idx + 1) % total

    cv2.destroyWindow(win)
    print("[REVIEW] Closed.")


# ═══════════════════════════════════════════════════════════════
# AUTO-ANNOTATOR  (forward/backward KLT validation, v3)
# ═══════════════════════════════════════════════════════════════
class AutoAnnotator:
    """
    Generates pseudo-labels for missed-detection frames using forward and
    backward KLT optical-flow tracking, then validates that both directions
    agree before emitting a label.

    Core idea
    ---------
    A missed-detection gap looks like:

        Frame A  →  Frame B  →  Frame C  →  Frame D
        YOLO ✓       miss        miss        YOLO ✓

    For Frame B or C we want a pseudo-label, but we must be confident it is
    the drone and not a coincidental feature cluster.

    We validate by running KLT in both directions:
      Forward : A → B → C → D (from left anchor)
      Backward: D → C → B → A (from right anchor, reversed)

    If the forward prediction for a frame and the backward prediction for the
    same frame AGREE (IoU >= threshold OR centroid distance <= tolerance), the
    frame gets a label.  If they disagree the frame is REJECTED — no label is
    emitted, no training sample is created.

    This is far stronger than the v2 approach (which projected a single bbox
    forward and could silently fall back to a bare prediction with no evidence).

    Gap management
    --------------
    The annotator maintains:
      _pending_gap  : list of {"frame_idx", "frame", "fwd_bbox"} entries that
                      have been forward-tracked but not yet validated (because
                      the right anchor has not appeared yet).

    When YOLO fires again after a gap, call close_gap(right_anchor_frame,
    right_bbox, right_frame_idx) to run the backward pass and emit validated
    labels.

    The main loop calls:
      push_missed(frame, frame_idx, last_bbox)  — on each YOLO-miss frame
      close_gap(frame, bbox, frame_idx)         — on next YOLO detection
      flush_unvalidated()                       — at end-of-video (or gap too long)

    Returns
    -------
    annotate() is gone.  The caller uses push_missed / close_gap instead.
    close_gap returns a list of (frame, corners) tuples for every accepted
    pseudo-label in the closed gap.
    """

    def __init__(self, detector=None):
        self._pending_gap: list = []   # {"frame_idx", "frame", "fwd_bbox", "fwd_pts_count"}
        self._left_anchor: dict = None  # {"frame", "bbox", "frame_idx", "conf"}
        self._detector = detector       # YOLODetector ref for local ROI refinement (optional)

    # ------------------------------------------------------------------
    # PUBLIC API
    # ------------------------------------------------------------------

    def set_anchor(self, frame, bbox, frame_idx, conf):
        """Record a confirmed YOLO detection as the left anchor for future gaps."""
        self._left_anchor = {
            "frame": frame.copy(),
            "bbox": bbox,
            "frame_idx": frame_idx,
            "conf": float(conf),
        }
        # A new confirmed detection also closes any pending gap from the left side
        # (this happens when the system is re-detecting after being in tracking mode)
        self._pending_gap.clear()

    def push_missed(self, frame, frame_idx):
        """
        Called each time YOLO finds nothing and we want to forward-track.
        Runs one KLT step from the previous frame in the pending gap (or from
        the left anchor if this is the first miss).

        Returns the forward-tracked bbox for this frame (or None if tracking lost).
        The entry is stored internally; validate later with close_gap().
        """
        if self._left_anchor is None:
            return None
        if self._left_anchor["conf"] < AUTO_ANNO_MIN_CONFIDENCE:
            return None
        if len(self._pending_gap) >= AUTO_ANNO_MAX_GAP_FRAMES:
            # Gap is too long to validate reliably; clear and give up
            self._pending_gap.clear()
            return None

        # Previous frame is either the last item in the pending gap or the anchor
        if self._pending_gap:
            prev_entry = self._pending_gap[-1]
            prev_frame = prev_entry["frame"]
            prev_bbox  = prev_entry["fwd_bbox"]
        else:
            prev_frame = self._left_anchor["frame"]
            prev_bbox  = self._left_anchor["bbox"]

        if prev_bbox is None:
            return None

        fwd_bbox, n_pts = self._klt_project(prev_frame, frame, prev_bbox)

        self._pending_gap.append({
            "frame_idx": frame_idx,
            "frame": frame.copy(),
            "fwd_bbox": fwd_bbox,          # None if tracking was lost
            "fwd_pts": n_pts,
        })
        return fwd_bbox

    def close_gap(self, right_frame, right_bbox, right_frame_idx):
        """
        Called when YOLO detects the drone again after a gap.
        Runs KLT backward from right_frame through the pending gap and
        emits pseudo-labels only for frames where forward and backward agree.

        Returns list of {"frame", "corners", "frame_idx", "quality"} dicts,
        one per validated pseudo-label.  May be empty if nothing validated.
        """
        if not self._pending_gap:
            return []
        if right_bbox is None:
            self._pending_gap.clear()
            return []

        gap_len = len(self._pending_gap)
        # Backward-track: start from right_frame and go in reverse order
        bwd_bboxes = [None] * gap_len
        bwd_pts    = [0]    * gap_len

        prev_bwd_frame = right_frame
        prev_bwd_bbox  = right_bbox

        for i in range(gap_len - 1, -1, -1):
            entry = self._pending_gap[i]
            bwd_b, n_p = self._klt_project(prev_bwd_frame, entry["frame"], prev_bwd_bbox)
            bwd_bboxes[i] = bwd_b
            bwd_pts[i]    = n_p
            # Next iteration uses this frame's image and the backward-tracked bbox
            prev_bwd_frame = entry["frame"]                           
            prev_bwd_bbox  = bwd_b if bwd_b is not None else prev_bwd_bbox

        # Validate each gap frame
        validated = []
        for i, entry in enumerate(self._pending_gap):
            fwd_b = entry["fwd_bbox"]
            bwd_b = bwd_bboxes[i]
            f_pts = entry["fwd_pts"]
            b_pts = bwd_pts[i]

            label, quality, reason = self._validate(fwd_b, bwd_b, f_pts, b_pts)
            if label is not None:
                fx, fy, fw, fh = label
                # Pad the KLT result — this becomes the SEARCH region for local YOLO.
                # 25% per side (min 8 px) ensures the drone sits inside the box
                # even when KLT slightly undershoots the true drone extent.
                pad_x = max(8.0, fw * 0.3)
                pad_y = max(8.0, fh * 0.3)
                H_f, W_f = entry["frame"].shape[:2]
                sx = max(0.0,  fx - pad_x)
                sy = max(0.0,  fy - pad_y)
                sw = min(W_f - sx, fw + 2 * pad_x)
                sh = min(H_f - sy, fh + 2 * pad_y)
                search_bbox = (sx, sy, sw, sh)

                # ── Local YOLO refinement ──────────────────────────────────
                # Run the detector on the padded KLT crop.  If YOLO finds the
                # drone inside the crop, use its precise OBB as the label.
                # If YOLO misses, fall back to the padded KLT box (still useful).
                yolo_corners = self._local_yolo_refine(
                    entry["frame"], search_bbox, self._detector
                )

                if yolo_corners is not None:
                    corners = yolo_corners
                    reason += "+yolo_refined"
                    quality = min(1.0, quality + 0.15)   # small bonus for YOLO confirmation
                else:
                    # Fallback: use the padded KLT box as the label
                    corners = np.array([
                        [sx,      sy],
                        [sx + sw, sy],
                        [sx + sw, sy + sh],
                        [sx,      sy + sh],
                    ], dtype=np.float32)
                    reason += "+klt_padded"

                validated.append({
                    "frame":     entry["frame"],
                    "corners":   corners,
                    "frame_idx": entry["frame_idx"],
                    "quality":   quality,
                    "reason":    reason,
                })
            # else: rejected — no label emitted

        self._pending_gap.clear()
        return validated

    def flush_unvalidated(self):
        """Discard any pending gap without a right anchor (end-of-video, etc.)."""
        n = len(self._pending_gap)
        self._pending_gap.clear()
        return n

    # ------------------------------------------------------------------
    # INTERNALS
    # ------------------------------------------------------------------

    @staticmethod
    def _local_yolo_refine(frame, search_bbox, detector):
        """
        Crop the padded KLT search region from frame, run the YOLO detector
        on that crop, and return the best detection as OBB corners in
        full-frame pixel coordinates.

        Returns np.ndarray shape (4, 2) if a detection is found, else None.

        Why crop instead of running on the full frame?
          - The drone occupies a larger fraction of the crop → YOLO is more
            likely to fire even at low confidence.
          - We explicitly avoid returning detections outside the search region,
            so false positives from other parts of the frame cannot sneak in.
        """
        if detector is None:
            return None

        sx, sy, sw, sh = map(int, search_bbox)
        H, W = frame.shape[:2]
        sx  = max(0, sx);  sy  = max(0, sy)
        sx2 = min(W, sx + sw);  sy2 = min(H, sy + sh)
        if sx2 <= sx or sy2 <= sy:
            return None

        crop = frame[sy:sy2, sx:sx2]
        if crop.size == 0:
            return None

        # Run at a lower confidence threshold than the live detector uses —
        # we are already spatially constrained to the KLT search region so
        # false positives from the broader scene are not a concern.
        device = 0 if __import__("torch").cuda.is_available() else "cpu"
        try:
            with detector.lock:
                model = detector.model
            results = model.predict(
                crop,
                conf=max(0.10, detector.conf * 0.5),   # half the normal threshold
                iou=detector.iou,
                imgsz=detector.img_size,
                device=device,
                verbose=False,
            )[0]
        except Exception:
            return None

        crop_h, crop_w = crop.shape[:2]
        best_conf = -1.0
        best_corners = None

        # OBB model path — preserves rotation
        if hasattr(results, "obb") and results.obb is not None and len(results.obb):
            boxes = results.obb.xyxyxyxy.cpu().numpy()   # (N, 4, 2) in crop coords
            confs = results.obb.conf.cpu().numpy()
            for box, conf in zip(boxes, confs):
                if conf > best_conf:
                    best_conf = conf
                    # Translate crop-relative corners → full-frame coords
                    best_corners = box.astype(np.float32) + np.array([sx, sy], dtype=np.float32)

        # Axis-aligned fallback
        elif hasattr(results, "boxes") and results.boxes is not None and len(results.boxes):
            confs = results.boxes.conf.cpu().numpy()
            xyxys = results.boxes.xyxy.cpu().numpy()
            for xyxy, conf in zip(xyxys, confs):
                if conf > best_conf:
                    best_conf = conf
                    bx1, by1, bx2, by2 = xyxy
                    # Translate to full-frame and convert to 4-corner format
                    bx1 += sx;  by1 += sy
                    bx2 += sx;  by2 += sy
                    best_corners = np.array([
                        [bx1, by1], [bx2, by1],
                        [bx2, by2], [bx1, by2],
                    ], dtype=np.float32)

        return best_corners  # None if no detection

    @staticmethod
    def _klt_project(prev_frame, curr_frame, bbox):
        """
        Project bbox from prev_frame to curr_frame using KLT sparse optical flow.
        Returns (new_bbox_xywh, n_good_points).
        new_bbox_xywh is None if tracking fails.
        """
        if bbox is None:
            return None, 0

        x, y, w, h = map(int, bbox)
        H, W = prev_frame.shape[:2]
        x  = max(0, x);  y  = max(0, y)
        x2 = min(W, x + w);  y2 = min(H, y + h)
        if x2 <= x or y2 <= y:
            return None, 0

        prev_gray = cv2.equalizeHist(cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY))
        curr_gray = cv2.equalizeHist(cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY))

        mask = np.zeros_like(prev_gray)
        mask[y:y2, x:x2] = 255
        pts = cv2.goodFeaturesToTrack(
            prev_gray, mask=mask, maxCorners=60,
            qualityLevel=0.01, minDistance=2, blockSize=3
        )
        if pts is None or len(pts) < FWD_BWD_MIN_TRACK_POINTS:
            return None, 0

        new_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray, curr_gray, pts, None, **LK_PARAMS
        )
        if new_pts is None or status is None:
            return None, 0

        good_new = new_pts[status.ravel() == 1]
        good_old = pts[status.ravel() == 1]

        # Forward-backward error filter for extra robustness
        if len(good_new) >= FWD_BWD_MIN_TRACK_POINTS:
            pts_back, back_status, _ = cv2.calcOpticalFlowPyrLK(
                curr_gray, prev_gray, good_new, None, **LK_PARAMS
            )
            if pts_back is not None and back_status is not None:
                fb_err = np.linalg.norm(
                    good_old.reshape(-1, 2) - pts_back.reshape(-1, 2), axis=1
                )
                keep = (back_status.ravel() == 1) & (fb_err < 2.0)
                good_new = good_new[keep]
                good_old = good_old[keep]

        if len(good_new) < FWD_BWD_MIN_TRACK_POINTS:
            return None, len(good_new)

        # Reshape from (N,1,2) → (N,2) before indexing coordinates
        gn = good_new.reshape(-1, 2)
        go = good_old.reshape(-1, 2)
        dx = float(np.median(gn[:, 0] - go[:, 0]))
        dy = float(np.median(gn[:, 1] - go[:, 1]))
        return (x + dx, y + dy, w, h), len(good_new)

    @staticmethod
    def _validate(fwd_b, bwd_b, fwd_pts, bwd_pts):
        """
        Compare forward and backward bbox predictions for a single frame.

        Returns (accepted_bbox, quality_score, reason_str).
        accepted_bbox is None if the frame should be REJECTED.
        quality_score in [0, 1] reflects agreement strength.
        """
        if fwd_b is None or bwd_b is None:
            return None, 0.0, f"track_lost(fwd={'ok' if fwd_b else 'none'},bwd={'ok' if bwd_b else 'none'})"

        if fwd_pts < FWD_BWD_MIN_TRACK_POINTS or bwd_pts < FWD_BWD_MIN_TRACK_POINTS:
            return None, 0.0, f"too_few_points(fwd={fwd_pts},bwd={bwd_pts})"

        # Convert to xyxy for IoU
        fx, fy, fw, fh = fwd_b
        bx, by, bw, bh = bwd_b
        f_xyxy = (fx, fy, fx + fw, fy + fh)
        b_xyxy = (bx, by, bx + bw, by + bh)
        iou = iou_xyxy(f_xyxy, b_xyxy)

        # Centroid distance normalised by the mean bbox diagonal
        fc_x, fc_y = fx + fw / 2, fy + fh / 2
        bc_x, bc_y = bx + bw / 2, by + bh / 2
        centroid_dist = np.hypot(fc_x - bc_x, fc_y - bc_y)
        mean_diag = (np.hypot(fw, fh) + np.hypot(bw, bh)) / 2.0
        dist_ratio = centroid_dist / max(1.0, mean_diag)

        agrees = (iou >= FWD_BWD_MIN_IOU) or (dist_ratio <= FWD_BWD_MAX_CENTROID_DIST_RATIO)

        if not agrees:
            return None, 0.0, f"disagreement(iou={iou:.2f},dist_ratio={dist_ratio:.2f})"

        # Blend forward and backward bbox as the label (equal weight)
        label = (
            (fx + bx) / 2,
            (fy + by) / 2,
            (fw + bw) / 2,
            (fh + bh) / 2,
        )
        # Quality: 1.0 = perfect overlap, 0.5 = borderline distance agreement
        quality = max(iou, max(0.0, 1.0 - dist_ratio / FWD_BWD_MAX_CENTROID_DIST_RATIO) * 0.7)
        reason = f"fwd+bwd_ok(iou={iou:.2f},dr={dist_ratio:.2f},pts={fwd_pts}+{bwd_pts})"
        return label, float(quality), reason



# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════
def main():
    global _session_stats

    cap = cv2.VideoCapture(VIDEO_FILE)
    if not cap.isOpened():
        print(f"ERROR: cannot open {VIDEO_FILE}")
        return

    detector = YOLODetector(MODEL_PATH, conf=YOLO_CONF, iou=YOLO_IOU, img_size=YOLO_SIZE)
    tracker  = OpticalFlowTracker(max_corners=MAX_CORNERS, quality_level=QUALITY_LEVEL, min_distance=MIN_DISTANCE)

    stats = SessionStats()
    _session_stats = stats

    cv2.namedWindow("Drone Detection + Learning", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Drone Detection + Learning", DISPLAY_W, DISPLAY_H)

    tracking         = False
    frame_count      = 0
    paused           = False
    show_dets        = True
    corrections_made = 0
    frame            = None

    # ── Consecutive YOLO-miss counter ────────────────────────────────────────
    # Incremented only when YOLO actually runs and finds nothing.
    # KLT-tracking frames do NOT increment this (unlike v2).
    yolo_miss_streak = 0
    
    # Track average detection size to filter out very small erroneous pseudo-labels
    avg_det_w, avg_det_h = 0.0, 0.0
    det_count_for_avg = 0

    # ── Auto-annotator (v3: forward/backward KLT + local YOLO refinement) ───
    auto_annotator = AutoAnnotator(detector=detector)
    auto_anno_made = 0
    all_annotations = []     # full log for end-of-session review

    # ── Pending pseudo-labels: tracked frames waiting for gap to close ────────
    # Format: {"frame": ndarray, "frame_idx": int, "fwd_bbox": tuple|None}
    # We accumulate these here in the main loop so the annotator state machine
    # is easy to follow.

    print("\nControls: D-detections  P-pause  R-reset track  C-correct  U-undo model  T-train now  ESC-quit\n")
    print(f"[AUTO-ANNO v3] Enabled={AUTO_CORRECT_ENABLED}  "
          f"trigger={AUTO_CORRECT_NO_DETECTION_FRAMES} YOLO-miss frames  "
          f"max_gap={AUTO_ANNO_MAX_GAP_FRAMES}  "
          f"fallback_to_manual={AUTO_CORRECT_FALLBACK_TO_MANUAL}\n")

    def _buffer_and_maybe_train(frm, corners, source_tag):
        """Helper: add (frame, corners) to CORRECTION_BUFFER, log annotation,
        and trigger batch fine-tune if the buffer is full."""
        nonlocal corrections_made, auto_anno_made
        corrections_made += 1
        stats.corrections_made += 1
        if source_tag == "auto":
            auto_anno_made += 1
        CORRECTION_BUFFER.append((frm.copy(), corners.copy()))
        all_annotations.append({"frame": frm.copy(), "corners": corners.copy(),
                                 "source": source_tag, "index": corrections_made})
        if len(CORRECTION_BUFFER) >= CORRECTIONS_BUFFER_SIZE and not detector.is_finetuning:
            print(f"\n[AUTO-TRAIN] Buffer full ({len(CORRECTION_BUFFER)} corrections), starting fine-tune...")
            detector.finetune_on_corrections_batch_async(CORRECTION_BUFFER.copy(), on_done=_on_batch_done)
            CORRECTION_BUFFER.clear()

    while True:
        t_frame_start = time.time()

        if not paused:
            ret, frame = cap.read()
            if not ret:
                print(f"\n[END OF VIDEO] {frame_count} frames processed.")
                print(f"[END OF VIDEO] Total annotations: {corrections_made} (auto: {auto_anno_made})")
                # Flush any pending gap (no right anchor will arrive)
                n_flushed = auto_annotator.flush_unvalidated()
                if n_flushed:
                    print(f"[AUTO-ANNO] Flushed {n_flushed} unvalidated pending frames at end-of-video.")
                break

            frame_count += 1
            disp = frame.copy()

            # ── YOLO detection (every frame when not tracking; every DETECT_IDLE_EVERY when tracking) ──
            run_yolo = (not tracking) or (frame_count % DETECT_IDLE_EVERY == 0)
            yolo_detections = []
            if run_yolo and not detector.is_finetuning:
                yolo_detections = detector.detect(frame)
                stats.record_detection(yolo_detections, model_updated=detector.update_count > 0)

            if yolo_detections:
                # ── YOLO found the drone ──────────────────────────────────────
                best = max(yolo_detections, key=lambda d: d[4])
                x, y, w, h, conf, cls = best
                det_bbox = (x, y, w, h)

                # Update rolling average size
                if det_count_for_avg == 0:
                    avg_det_w, avg_det_h = float(w), float(h)
                else:
                    avg_det_w = 0.9 * avg_det_w + 0.1 * float(w)
                    avg_det_h = 0.9 * avg_det_h + 0.1 * float(h)
                det_count_for_avg += 1

                # ── Close any pending gap with this detection as right anchor ─
                if AUTO_CORRECT_ENABLED and not detector.is_finetuning:
                    validated = auto_annotator.close_gap(frame, det_bbox, frame_count)
                    for v in validated:
                        # Reject overly small annotations based on average size
                        if det_count_for_avg > 0:
                            x1, y1, x2, y2 = obb_to_axis_aligned_bbox(v["corners"])
                            bw, bh = x2 - x1, y2 - y1
                            avg_diag = np.hypot(avg_det_w, avg_det_h)
                            box_diag = np.hypot(bw, bh)
                            if box_diag < 0.4 * avg_diag:
                                print(f"[AUTO-ANNO] Rejected frame={v['frame_idx']} due to size (diag={box_diag:.1f} < {0.4*avg_diag:.1f})")
                                continue

                        auto_anno_made += 1
                        print(f"[AUTO-ANNO #{auto_anno_made}] frame={v['frame_idx']} "
                              f"quality={v['quality']:.2f} reason={v['reason']} — "
                              f"buffered ({len(CORRECTION_BUFFER)+1}/{CORRECTIONS_BUFFER_SIZE})")
                        _buffer_and_maybe_train(v["frame"], v["corners"], "auto")
                        # draw validated annotation on the display for feedback
                        pts = v["corners"].astype(int).reshape(-1, 1, 2)
                        s_disp = disp.shape[0] / 540.0
                        cv2.polylines(disp, [pts], True, (255, 180, 0), max(1, int(1*s_disp)))

                # ── Update annotator anchor with this fresh detection ─────────
                auto_annotator.set_anchor(frame, det_bbox, frame_count, conf)
                yolo_miss_streak = 0

                # ── (Re-)initialise KLT tracker ───────────────────────────────
                if show_dets:
                    draw_detections(disp, yolo_detections, detector.class_names)
                if tracker.init(frame, det_bbox, confidence=conf):
                    tracking = True

            else:
                # ── YOLO missed ───────────────────────────────────────────────
                if run_yolo:
                    yolo_miss_streak += 1

                # ── Forward-track this frame while in an open gap ─────────────
                if (AUTO_CORRECT_ENABLED
                        and yolo_miss_streak >= AUTO_CORRECT_NO_DETECTION_FRAMES
                        and not detector.is_finetuning):
                    fwd = auto_annotator.push_missed(frame, frame_count)
                    # fwd is the forward-tracked bbox (may be None if track lost)
                    # We don't emit a label here — we wait for close_gap() to validate.

            # ── KLT tracking update ───────────────────────────────────────────
            if tracking:
                ok, bbox = tracker.update(frame)
                if ok:
                    draw_track(disp, bbox, tracker.get_points(), tracker.get_confidence())
                else:
                    tracking = False

            stats.record_frame(time.time() - t_frame_start)

        else:
            # Paused
            if frame is not None:
                disp = frame.copy()
            else:
                disp = np.zeros((DISPLAY_H, DISPLAY_W, 3), dtype=np.uint8)
            s_disp = disp.shape[0] / 540.0
            cv2.putText(disp, "PAUSED", (int(disp.shape[1] // 2 - 50*s_disp), int(disp.shape[0] // 2)),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0*s_disp, (0, 255, 255), max(1, int(2*s_disp)))

        # ── HUD ──────────────────────────────────────────────────────────────
        s_disp = disp.shape[0] / 540.0
        status = "TRAINING" if detector.is_finetuning else ("TRACKING" if tracking else "WAITING")
        color  = ((0, 165, 255) if detector.is_finetuning
                  else ((0, 255, 0) if tracking else (0, 255, 255)))
        cv2.putText(disp,
                    f"Frame:{frame_count} {status} "
                    f"Corrections:{corrections_made}(auto:{auto_anno_made}) "
                    f"Buf:{len(CORRECTION_BUFFER)} Updates:{detector.update_count}",
                    (int(10*s_disp), int(25*s_disp)), cv2.FONT_HERSHEY_SIMPLEX, 0.50*s_disp, color, max(1, int(2*s_disp)))
        cv2.putText(disp, "D:dets P:pause R:reset C:correct T:train U:undo ESC:quit",
                    (int(10*s_disp), int(disp.shape[0] - 10*s_disp)), cv2.FONT_HERSHEY_SIMPLEX, 0.40*s_disp, (200, 200, 200), max(1, int(1*s_disp)))

        cv2.imshow("Drone Detection + Learning", disp)
        key = cv2.waitKey(1) & 0xFF

        if key == 27:
            if detector.is_finetuning:
                print("[INFO] ESC — fine-tune still running, waiting...")
            break
        elif key in (ord('p'), ord('P')):
            paused = not paused
        elif key in (ord('d'), ord('D')):
            show_dets = not show_dets
        elif key in (ord('r'), ord('R')):
            tracking = False
        elif key in (ord('u'), ord('U')):
            detector.rollback()
        elif key in (ord('t'), ord('T')):
            if CORRECTION_BUFFER and not detector.is_finetuning:
                print(f"\n[MANUAL TRIGGER] Training on {len(CORRECTION_BUFFER)} buffered corrections "
                      f"(replay={REPLAY_SAMPLES_FORCED})...")
                detector.finetune_on_corrections_batch_async(
                    CORRECTION_BUFFER.copy(), on_done=_on_batch_done,
                    replay_count=REPLAY_SAMPLES_FORCED
                )
                CORRECTION_BUFFER.clear()
        elif key in (ord('c'), ord('C')) and frame is not None:
            ui = ManualCorrectionUI(frame)
            corners = ui.show_and_get_corners()
            if corners is not None:
                print(f"[CORRECTION #{corrections_made + 1}] Manual — buffering "
                      f"({len(CORRECTION_BUFFER) + 1}/{CORRECTIONS_BUFFER_SIZE})")
                _buffer_and_maybe_train(frame, corners, "manual")

                # Treat manual correction as a confirmed anchor so the annotator
                # can forward-track from it in subsequent frames
                x1, y1, x2, y2 = obb_to_axis_aligned_bbox(corners)
                man_bbox = (x1, y1, x2 - x1, y2 - y1)
                auto_annotator.set_anchor(frame, man_bbox, frame_count, conf=1.0)
                yolo_miss_streak = 0
                if tracker.init(frame, man_bbox, confidence=1.0):
                    tracking = True
                    print("[CORRECTION] Tracker re-initialised from manual bbox")

    cap.release()
    cv2.destroyAllWindows()

    print(f"\nDone. Corrections: {corrections_made} | Model updates: {detector.update_count}")
    show_annotation_review(all_annotations)
    stats.print_report()

    if detector.is_finetuning and detector._finetune_thread is not None:
        print("\n[SHUTDOWN] Fine-tune still running — waiting (Ctrl+C to force-quit)...")
        try:
            detector._finetune_thread.join()
            print("[SHUTDOWN] Fine-tune complete.")
        except KeyboardInterrupt:
            print("[SHUTDOWN] Force-quit. In-progress training discarded.")


if __name__ == "__main__":
    main()