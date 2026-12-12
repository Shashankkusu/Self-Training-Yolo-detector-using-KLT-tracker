import cv2
import numpy as np
import torch
from ultralytics import YOLO
from pathlib import Path
import shutil
import os

VIDEO_FILE = "2026-10-01 11-17-58.mp4"
MODEL_PATH = "best.pt"
DATASET_DIR = Path("finetune_dataset")
IMG_SIZE = 512
YOLO_CONF = 0.4
YOLO_IOU = 0.45

MAX_CORNERS = 100
QUALITY_LEVEL = 0.01
MIN_DISTANCE = 3
MIN_POINTS_THRESHOLD = 5

LK_PARAMS = dict(
    winSize=(21, 21),
    maxLevel=3,
    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03)
)

def rotated_corners(cx, cy, w, h, angle_deg):
    """Return 4 corners (TL, TR, BR, BL) of a box centered at (cx,cy), size (w,h), rotated by angle_deg."""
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
    return world

def corners_to_normalized_label(corners, img_w, img_h, class_id=0):
    flat = []
    for x, y in corners:
        flat.append(np.clip(x / img_w, 0.0, 1.0))
        flat.append(np.clip(y / img_h, 0.0, 1.0))
    return f"{class_id} " + " ".join(f"{v:.6f}" for v in flat)

def obb_to_axis_aligned_bbox(corners):
    xs = corners[:, 0]
    ys = corners[:, 1]
    return xs.min(), ys.min(), xs.max(), ys.max()

class ManualCorrectionUI:
    def __init__(self, frame):
        self.frame = frame.copy()
        self.drawing = False
        self.start_point = None
        self.end_point = None
        self.box = None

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
        win = "Draw box on drone | [ ] rotate | ENTER confirm | ESC skip"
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
                cv2.putText(disp, "Draw box on the missed drone (ESC if not in frame)", (int(10*s), int(30*s)),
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

def is_near_border(bbox, img_w, img_h, margin_ratio=0.08):
    """Returns True if the bounding box is close to the image edges."""
    x1, y1, x2, y2 = bbox
    margin_x = img_w * margin_ratio
    margin_y = img_h * margin_ratio
    if x1 < margin_x or y1 < margin_y or x2 > img_w - margin_x or y2 > img_h - margin_y:
        return True
    return False

class OpticalFlowTracker:
    def __init__(self, max_corners=50, quality_level=0.3, min_distance=7):
        self.max_corners = max_corners
        self.quality_level = quality_level
        self.min_distance = min_distance
        self.points = None
        self.prev_gray = None
        self.bbox = None

    def init(self, frame, bbox):
        x, y, w, h = map(int, bbox)
        self.bbox = (x, y, w, h)
        gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        mask = np.zeros_like(gray)
        H, W = gray.shape
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(W, x+w), min(H, y+h)
        if x2 <= x1 or y2 <= y1:
            return False
        mask[y1:y2, x1:x2] = 255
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

def main():
    if DATASET_DIR.exists():
        shutil.rmtree(DATASET_DIR)
    
    images_dir = DATASET_DIR / "images" / "train"
    labels_dir = DATASET_DIR / "labels" / "train"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Loading YOLO model: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)
    if torch.cuda.is_available():
        model.to("cuda")

    cap = cv2.VideoCapture(VIDEO_FILE)
    if not cap.isOpened():
        print(f"ERROR: cannot open {VIDEO_FILE}")
        return

    frame_count = 0
    saved_count = 0
    last_known_bbox = None
    
    tracker = OpticalFlowTracker(max_corners=MAX_CORNERS, quality_level=QUALITY_LEVEL, min_distance=MIN_DISTANCE)
    tracking_mode = False

    cv2.namedWindow("Auto-Annotator", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Auto-Annotator", 960, 540)

    print("\nStarting video processing...")
    print("If YOLO detects the drone, it's saved automatically.")
    print("If YOLO misses, the tracker takes over. If the tracker loses it AND it wasn't near the border, you will be prompted to draw the box.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        frame_count += 1
        img_h, img_w = frame.shape[:2]
        s = img_h / 540.0
        
        # 1. Run YOLO inference
        results = model.predict(frame, conf=YOLO_CONF, iou=YOLO_IOU, imgsz=IMG_SIZE, verbose=False)[0]
        
        best_conf = -1
        best_corners = None
        
        # 2. Extract best detection
        if hasattr(results, "obb") and results.obb is not None and len(results.obb):
            boxes = results.obb.xyxyxyxy.cpu().numpy()
            confs = results.obb.conf.cpu().numpy()
            for box, conf in zip(boxes, confs):
                if conf > best_conf:
                    best_conf = conf
                    best_corners = box
                    
        elif hasattr(results, "boxes") and results.boxes is not None and len(results.boxes):
            confs = results.boxes.conf.cpu().numpy()
            xywhs = results.boxes.xywh.cpu().numpy()
            for xywh, conf in zip(xywhs, confs):
                if conf > best_conf:
                    best_conf = conf
                    cx, cy, w, h = xywh
                    best_corners = np.array([
                        [cx-w/2, cy-h/2], [cx+w/2, cy-h/2],
                        [cx+w/2, cy+h/2], [cx-w/2, cy+h/2]
                    ], dtype=np.float32)

        disp = frame.copy()

        # 3. Handle Detection vs Miss
        if best_corners is not None:
            # Detected! Save automatically.
            x1, y1, x2, y2 = obb_to_axis_aligned_bbox(best_corners)
            last_known_bbox = (x1, y1, x2, y2)
            
            if tracker.init(frame, (x1, y1, x2-x1, y2-y1)):
                tracking_mode = True
            
            sample_id = f"frame_{frame_count:06d}_auto"
            cv2.imwrite(str(images_dir / f"{sample_id}.jpg"), frame)
            (labels_dir / f"{sample_id}.txt").write_text(corners_to_normalized_label(best_corners, img_w, img_h, 0) + "\n")
            saved_count += 1
            
            pts = best_corners.astype(int).reshape(-1, 1, 2)
            cv2.polylines(disp, [pts], True, (0, 255, 255), max(1, int(2*s)))
            cv2.putText(disp, f"AUTO {best_conf:.2f}", (int(x1), int(y1-5*s)), cv2.FONT_HERSHEY_SIMPLEX, 0.5*s, (0, 255, 255), max(1, int(1*s)))
            
        else:
            # Missed! Try tracking first
            tracked_success = False
            if tracking_mode:
                ok, t_bbox = tracker.update(frame)
                if ok:
                    x, y, w, h = t_bbox
                    last_known_bbox = (x, y, x+w, y+h)
                    
                    cx, cy = x + w/2.0, y + h/2.0
                    track_corners = rotated_corners(cx, cy, w, h, 0.0)
                    
                    sample_id = f"frame_{frame_count:06d}_tracked"
                    cv2.imwrite(str(images_dir / f"{sample_id}.jpg"), frame)
                    (labels_dir / f"{sample_id}.txt").write_text(corners_to_normalized_label(track_corners, img_w, img_h, 0) + "\n")
                    saved_count += 1
                    
                    pts = track_corners.astype(int).reshape(-1, 1, 2)
                    cv2.polylines(disp, [pts], True, (0, 255, 0), max(1, int(2*s)))
                    cv2.putText(disp, "TRACKED", (int(x), int(y-5*s)), cv2.FONT_HERSHEY_SIMPLEX, 0.5*s, (0, 255, 0), max(1, int(1*s)))
                    
                    tracked_success = True
                else:
                    tracking_mode = False

            if not tracked_success:
                if last_known_bbox is not None:
                    if is_near_border(last_known_bbox, img_w, img_h, margin_ratio=0.08):
                        print(f"Frame {frame_count}: YOLO & Tracker missed, but last known position near edge. Assuming it left.")
                        last_known_bbox = None
                        tracking_mode = False
                    else:
                        print(f"Frame {frame_count}: YOLO & Tracker missed! Requesting manual annotation...")
                        ui = ManualCorrectionUI(frame)
                        corners = ui.show_and_get_corners()
                        if corners is not None:
                            x1, y1, x2, y2 = obb_to_axis_aligned_bbox(corners)
                            last_known_bbox = (x1, y1, x2, y2)
                            
                            if tracker.init(frame, (x1, y1, x2-x1, y2-y1)):
                                tracking_mode = True
                            
                            sample_id = f"frame_{frame_count:06d}_manual"
                            cv2.imwrite(str(images_dir / f"{sample_id}.jpg"), frame)
                            (labels_dir / f"{sample_id}.txt").write_text(corners_to_normalized_label(corners, img_w, img_h, 0) + "\n")
                            saved_count += 1
                            
                            pts = corners.astype(int).reshape(-1, 1, 2)
                            cv2.polylines(disp, [pts], True, (0, 0, 255), max(1, int(2*s)))
                        else:
                            last_known_bbox = None
                            tracking_mode = False
            
        # Draw status HUD
        cv2.putText(disp, f"Frame: {frame_count} | Saved Dataset Images: {saved_count}", (int(10*s), int(30*s)), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8*s, (0, 255, 0), max(1, int(2*s)))
        cv2.imshow("Auto-Annotator", disp)
        
        # Press ESC to stop collection early
        if cv2.waitKey(1) & 0xFF == 27:
            print("User interrupted data collection.")
            break

    cap.release()
    cv2.destroyAllWindows()
    
    print(f"\nDataset collection finished! Saved {saved_count} frames.")
    
    # 4. Fine-Tune the Model
    if saved_count > 0:
        print("\nStarting fine-tuning...")
        yaml_path = DATASET_DIR / "data.yaml"
        # We assume 1 class: 'UAV'
        names_list = ["UAV"]
        if hasattr(model, 'names') and len(model.names) > 0:
            names_list = [model.names[i] for i in range(len(model.names))]
            
        yaml_path.write_text(
            f"path: {DATASET_DIR.absolute()}\n"
            f"train: images/train\n"
            f"val: images/train\n"  # use train for validation to monitor overfit on this specific set
            f"nc: {len(names_list)}\n"
            f"names: {names_list}\n"
        )
        
        model.train(
            data=str(yaml_path),
            epochs=15,
            imgsz=IMG_SIZE,
            batch=8,
            lr0=0.0001,
            device=0 if torch.cuda.is_available() else "cpu",
            verbose=True,
            workers=0,
            save=True
        )
        
        print("\nFine-tuning completed!")
        print(f"Check the runs/obb/trainX folder for the newly trained weights (best.pt).")
    else:
        print("No images collected. Skipping training.")

if __name__ == "__main__":
    main()