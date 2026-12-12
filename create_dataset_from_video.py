"""
Create OBB (Oriented Bounding Box) dataset from video using YOLOv8L-OBB
Extract frames → Annotate with YOLOv8L-OBB → Create YOLO dataset → Train best.pt
"""

import cv2
import numpy as np
import os
from pathlib import Path
from ultralytics import YOLO
import shutil

# ═══════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════
VIDEO_FILE = "4.mp4"
OUTPUT_DIR = Path("drone_obb_dataset")
FRAMES_DIR = OUTPUT_DIR / "images" / "train"
LABELS_DIR = OUTPUT_DIR / "labels" / "train"
VAL_FRAMES_DIR = OUTPUT_DIR / "images" / "val"
VAL_LABELS_DIR = OUTPUT_DIR / "labels" / "val"

# YOLOv8L-OBB model (oriented bounding box)
OBB_MODEL = "yolov8l-obb.pt"  # Will download if not exists
TRAINING_MODEL = "best.pt"     # Your model to train

FRAME_SKIP = 3                 # Extract every 3rd frame
CONF_THRESHOLD = 0.3           # Detection confidence threshold
TRAIN_VAL_SPLIT = 0.8          # 80% train, 20% val

print(f"""
╔════════════════════════════════════════════════════════════════╗
║     YOLOv8L-OBB Dataset Creator from Video                    ║
║     Uses YOLOv8L-OBB to annotate → Creates YOLO dataset       ║
╚════════════════════════════════════════════════════════════════╝
""")
"''"
# ═══════════════════════════════════════════════════════════════
# STEP 1: Download YOLOv8L-OBB if not exists
# ═══════════════════════════════════════════════════════════════
def ensure_obb_model():
    """Download YOLOv8L-OBB model if needed"""
    print("\n[STEP 1] Checking YOLOv8L-OBB model...")
    
    if not Path(OBB_MODEL).exists():
        print(f"  Downloading {OBB_MODEL}...")
        model = YOLO(OBB_MODEL)
        print(f"  ✓ Downloaded {OBB_MODEL}")
    else:
        print(f"  ✓ {OBB_MODEL} already exists")
    
    return YOLO(OBB_MODEL)


# ═══════════════════════════════════════════════════════════════
# STEP 2: Extract Frames from Video
# ═══════════════════════════════════════════════════════════════
def extract_frames(video_path, output_dir, skip=3):
    """Extract frames from video"""
    print(f"\n[STEP 2] Extracting frames from {video_path}...")
    
    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    
    if not cap.isOpened():
        print(f"  ✗ ERROR: Cannot open {video_path}")
        return []
    
    frame_count = 0
    extracted_frames = []
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        if frame_count % skip == 0:
            filename = f"frame_{len(extracted_frames):05d}.jpg"
            filepath = output_dir / filename
            cv2.imwrite(str(filepath), frame)
            extracted_frames.append(filepath)
            
            if len(extracted_frames) % 20 == 0:
                print(f"  Extracted {len(extracted_frames)} frames...")
        
        frame_count += 1
    
    cap.release()
    print(f"  ✓ Extracted {len(extracted_frames)} frames from {frame_count} total frames")
    return extracted_frames


# ═══════════════════════════════════════════════════════════════
# STEP 3: Annotate Frames with YOLOv8L-OBB
# ═══════════════════════════════════════════════════════════════
def annotate_frames_obb(frames, obb_model, labels_dir, conf_threshold=0.3):
    """Annotate frames using YOLOv8L-OBB model"""
    print(f"\n[STEP 3] Annotating {len(frames)} frames with YOLOv8L-OBB...")
    
    labels_dir.mkdir(parents=True, exist_ok=True)
    annotated_count = 0
    total_detections = 0
    
    for idx, frame_path in enumerate(frames):
        # Run OBB inference
        results = obb_model.predict(
            str(frame_path), 
            conf=conf_threshold, 
            verbose=False
        )[0]
        
        # Get frame dimensions
        img = cv2.imread(str(frame_path))
        h, w = img.shape[:2]
        
        annotations = []
        
        # Extract OBB detections
        if hasattr(results, "obb") and results.obb is not None and len(results.obb):
            boxes = results.obb.xyxyxyxy.cpu().numpy()  # 4 corners
            confs = results.obb.conf.cpu().numpy()
            classes = results.obb.cls.cpu().numpy()
            
            for box, conf, cls in zip(boxes, confs, classes):
                # Normalize 4 corners to image dimensions
                normalized_coords = []
                for x, y in box:
                    norm_x = np.clip(x / w, 0, 1)
                    norm_y = np.clip(y / h, 0, 1)
                    normalized_coords.append(norm_x)
                    normalized_coords.append(norm_y)
                
                # YOLO OBB format: class x1 y1 x2 y2 x3 y3 x4 y4
                annotation = f"{int(cls)} " + " ".join(f"{v:.6f}" for v in normalized_coords)
                annotations.append(annotation)
                total_detections += 1
        
        # Save annotations
        if annotations:
            label_path = labels_dir / frame_path.stem
            label_path = label_path.with_suffix(".txt")
            with open(label_path, "w") as f:
                f.write("\n".join(annotations))
            annotated_count += 1
        
        if (idx + 1) % 20 == 0:
            print(f"  Processed {idx + 1}/{len(frames)} frames ({total_detections} detections)...")
    
    print(f"  ✓ Annotated {annotated_count}/{len(frames)} frames")
    print(f"  ✓ Total detections: {total_detections}")
    
    if annotated_count == 0:
        print("  ⚠ WARNING: No frames were annotated!")
        print("  The YOLOv8L-OBB model didn't detect anything.")
        print("  Try lowering CONF_THRESHOLD or check your video.")
    
    return annotated_count, total_detections


# ═══════════════════════════════════════════════════════════════
# STEP 4: Split into Train/Val
# ═══════════════════════════════════════════════════════════════
def split_train_val(frames_dir, labels_dir, val_frames_dir, val_labels_dir, split_ratio=0.8):
    """Split dataset into train and validation sets"""
    print(f"\n[STEP 4] Splitting into train/val (ratio: {split_ratio:.0%}/{1-split_ratio:.0%})...")
    
    # Create val directories
    val_frames_dir.mkdir(parents=True, exist_ok=True)
    val_labels_dir.mkdir(parents=True, exist_ok=True)
    
    # Get all frames
    all_frames = sorted(frames_dir.glob("*.jpg"))
    num_train = int(len(all_frames) * split_ratio)
    
    # Move val frames
    val_frames = all_frames[num_train:]
    moved_count = 0
    
    for frame_path in val_frames:
        label_path = labels_dir / frame_path.stem
        label_path = label_path.with_suffix(".txt")
        
        # Move frame
        shutil.move(str(frame_path), str(val_frames_dir / frame_path.name))
        
        # Move label
        if label_path.exists():
            shutil.move(str(label_path), str(val_labels_dir / label_path.name))
        
        moved_count += 1
    
    train_count = len(list(frames_dir.glob("*.jpg")))
    val_count = len(list(val_frames_dir.glob("*.jpg")))
    
    print(f"  ✓ Train: {train_count} frames")
    print(f"  ✓ Val: {val_count} frames")
    
    return train_count, val_count


# ═══════════════════════════════════════════════════════════════
# STEP 5: Create Dataset YAML
# ═══════════════════════════════════════════════════════════════
def create_dataset_yaml(dataset_root, model_path):
    """Create data.yaml for YOLO training"""
    print(f"\n[STEP 5] Creating dataset configuration...")
    
    # Determine if model uses OBB based on model file
    yaml_content = f"""path: {dataset_root}
train: images/train
val: images/val

nc: 1
names:
  0: drone
"""
    
    yaml_path = dataset_root / "data.yaml"
    yaml_path.write_text(yaml_content)
    print(f"  ✓ Created {yaml_path}")
    
    return yaml_path


# ═══════════════════════════════════════════════════════════════
# STEP 6: Train Best Model on Dataset
# ═══════════════════════════════════════════════════════════════
def train_model(dataset_yaml, model_path, epochs=100):
    """Train the model on OBB dataset"""
    print(f"\n[STEP 6] Training {model_path} on OBB dataset...")
    print(f"  Epochs: {epochs}")
    print(f"  This will take 1-3 hours depending on your GPU...")
    
    model = YOLO(model_path)
    
    # Detect task type from model
    task = getattr(model.model, 'task', 'detect')
    print(f"  Model task: {task}")
    
    results = model.train(
        data=str(dataset_yaml),
        epochs=epochs,
        imgsz=640,
        batch=8,
        patience=15,
        device=0,  # GPU device (0 = first GPU)
        save=True,
        verbose=True,
        augment=True,
        flipud=0.5,
        fliplr=0.5,
        mosaic=1.0,
    )
    
    print(f"\n  ✓ Training complete!")
    print(f"  Results: runs/")
    print(f"  Best model: runs/detect/train/weights/best.pt")
    
    return results


# ═══════════════════════════════════════════════════════════════
# STEP 7: Save Trained Model
# ═══════════════════════════════════════════════════════════════
def save_trained_model(src="runs/detect/train/weights/best.pt", dst="best_trained.pt"):
    """Save trained model"""
    print(f"\n[STEP 7] Saving trained model...")
    
    src_path = Path(src)
    dst_path = Path(dst)
    
    if src_path.exists():
        shutil.copy(str(src_path), str(dst_path))
        print(f"  ✓ Saved to {dst_path}")
        print(f"  File size: {dst_path.stat().st_size / 1e6:.1f} MB")
        return dst_path
    else:
        print(f"  ✗ ERROR: {src_path} not found!")
        return None


# ═══════════════════════════════════════════════════════════════
# STEP 8: Validate and Compare
# ═══════════════════════════════════════════════════════════════
def validate_models(video_path, original_model, trained_model):
    """Compare original vs trained model on video"""
    print(f"\n[STEP 8] Validating models on test frame...")
    
    # Get first frame from video
    cap = cv2.VideoCapture(str(video_path))
    ret, test_frame = cap.read()
    cap.release()
    
    if not ret:
        print("  ✗ Cannot read test frame")
        return
    
    test_frame_path = "test_frame.jpg"
    cv2.imwrite(test_frame_path, test_frame)
    
    # Test original model
    print(f"\n  Testing original model ({original_model})...")
    model_old = YOLO(original_model)
    results_old = model_old.predict(test_frame_path, conf=0.3, verbose=False)[0]
    
    old_detections = 0
    if hasattr(results_old, "obb") and results_old.obb is not None:
        old_detections = len(results_old.obb)
    elif hasattr(results_old, "boxes") and results_old.boxes is not None:
        old_detections = len(results_old.boxes)
    
    print(f"    Detections: {old_detections}")
    
    # Test trained model
    if Path(trained_model).exists():
        print(f"\n  Testing trained model ({trained_model})...")
        model_new = YOLO(trained_model)
        results_new = model_new.predict(test_frame_path, conf=0.3, verbose=False)[0]
        
        new_detections = 0
        if hasattr(results_new, "obb") and results_new.obb is not None:
            new_detections = len(results_new.obb)
        elif hasattr(results_new, "boxes") and results_new.boxes is not None:
            new_detections = len(results_new.boxes)
        
        print(f"    Detections: {new_detections}")
        
        improvement = ((new_detections - old_detections) / max(old_detections, 1)) * 100
        print(f"\n  Improvement: {improvement:+.0f}% ({old_detections} → {new_detections})")
    
    # Cleanup
    Path(test_frame_path).unlink(missing_ok=True)


# ═══════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ═══════════════════════════════════════════════════════════════
def main():
    try:
        # Step 1: Ensure OBB model
        obb_model = ensure_obb_model()
        
        # Step 2: Extract frames
        frames = extract_frames(VIDEO_FILE, FRAMES_DIR, skip=FRAME_SKIP)
        
        if not frames:
            print("\n✗ ERROR: No frames extracted!")
            return
        
        # Step 3: Annotate with OBB
        annotated, detections = annotate_frames_obb(
            frames, obb_model, LABELS_DIR, conf_threshold=CONF_THRESHOLD
        )
        
        if annotated == 0:
            print("\n✗ ERROR: No annotations created!")
            print("Try lowering CONF_THRESHOLD or check your video.")
            return
        
        # Step 4: Split train/val
        train_count, val_count = split_train_val(
            FRAMES_DIR, LABELS_DIR, VAL_FRAMES_DIR, VAL_LABELS_DIR, 
            split_ratio=TRAIN_VAL_SPLIT
        )
        
        # Step 5: Create YAML
        yaml_path = create_dataset_yaml(OUTPUT_DIR, TRAINING_MODEL)
        
        # Step 6: Train model
        train_model(yaml_path, TRAINING_MODEL, epochs=100)
        
        # Step 7: Save trained model
        trained_model = save_trained_model()
        
        # Step 8: Validate
        if trained_model:
            validate_models(VIDEO_FILE, TRAINING_MODEL, str(trained_model))
        
        # Print summary
        print("\n" + "="*70)
        print("✓ DATASET CREATION AND TRAINING COMPLETE!")
        print("="*70)
        print(f"""
Dataset created: {OUTPUT_DIR}/
  ├─ images/train/  ({train_count} frames)
  ├─ images/val/    ({val_count} frames)
  ├─ labels/train/  (OBB annotations)
  ├─ labels/val/
  └─ data.yaml

Model trained: best_trained.pt

Next steps:
  1. Backup original: mv best.pt best_original.pt
  2. Use new model:   mv best_trained.pt best.pt
  3. Test it:         python a.py

Or compare models first:
  python -c "from ultralytics import YOLO; m = YOLO('best_trained.pt'); m.predict('1.mp4')"
""")
        
    except Exception as e:
        print(f"\n✗ ERROR: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
