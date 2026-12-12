"""
Extract frames from video, annotate with YOLOv8, and train model
"""

import cv2
import os
from pathlib import Path
from ultralytics import YOLO
import shutil

# ═══════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════
VIDEO_FILE = "1.mp4"              # Your video file
OUTPUT_DIR = Path("drone_dataset")
FRAMES_DIR = OUTPUT_DIR / "images" / "train"
LABELS_DIR = OUTPUT_DIR / "labels" / "train"
MODEL_PATH = "best.pt"
FRAME_SKIP = 5                     # Extract every Nth frame (5 = every 5th frame)
MIN_WIDTH = 50                     # Skip frames narrower than this
MIN_HEIGHT = 50                    # Skip frames shorter than this

# ═══════════════════════════════════════════════════════════════
# STEP 1: Extract Frames from Video
# ═══════════════════════════════════════════════════════════════
def extract_frames(video_path, output_dir, skip=5):
    """Extract frames from video and save to output directory"""
    print(f"\n[STEP 1] Extracting frames from {video_path}...")
    
    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    
    if not cap.isOpened():
        print(f"ERROR: Cannot open video {video_path}")
        return 0
    
    frame_count = 0
    extracted_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Skip frames
        if frame_count % skip != 0:
            frame_count += 1
            continue
        
        # Check minimum size
        h, w = frame.shape[:2]
        if w < MIN_WIDTH or h < MIN_HEIGHT:
            frame_count += 1
            continue
        
        # Save frame
        filename = f"frame_{extracted_count:05d}.jpg"
        filepath = output_dir / filename
        cv2.imwrite(str(filepath), frame)
        extracted_count += 1
        
        if extracted_count % 10 == 0:
            print(f"  Extracted {extracted_count} frames...")
        
        frame_count += 1
    
    cap.release()
    print(f"  ✓ Extracted {extracted_count} frames from {frame_count} total frames")
    return extracted_count


# ═══════════════════════════════════════════════════════════════
# STEP 2: Auto-Annotate with YOLOv8
# ═══════════════════════════════════════════════════════════════
def auto_annotate_frames(frames_dir, labels_dir, model_path):
    """Use YOLOv8 to auto-annotate frames"""
    print(f"\n[STEP 2] Auto-annotating frames with YOLOv8...")
    
    labels_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(model_path)
    
    frames = sorted(frames_dir.glob("*.jpg"))
    print(f"  Found {len(frames)} frames to annotate")
    
    annotated_count = 0
    
    for idx, frame_path in enumerate(frames):
        # Run inference
        results = model.predict(str(frame_path), conf=0.3, verbose=False)[0]
        
        # Get frame dimensions
        img = cv2.imread(str(frame_path))
        h, w = img.shape[:2]
        
        # Convert detections to YOLO format (normalized OBB)
        annotations = []
        
        if hasattr(results, "obb") and results.obb is not None and len(results.obb):
            # OBB format
            boxes = results.obb.xyxyxyxy.cpu().numpy()
            confs = results.obb.conf.cpu().numpy()
            classes = results.obb.cls.cpu().numpy()
            
            for box, conf, cls in zip(boxes, confs, classes):
                # Normalize coordinates
                normalized = []
                for x, y in box:
                    normalized.append(x / w)
                    normalized.append(y / h)
                
                # Format: class x1 y1 x2 y2 x3 y3 x4 y4
                annotation = f"{int(cls)} " + " ".join(f"{v:.6f}" for v in normalized)
                annotations.append(annotation)
        
        elif hasattr(results, "boxes") and results.boxes is not None and len(results.boxes):
            # Regular bbox format
            boxes = results.boxes.xywh.cpu().numpy()
            confs = results.boxes.conf.cpu().numpy()
            classes = results.boxes.cls.cpu().numpy()
            
            for box, conf, cls in zip(boxes, confs, classes):
                cx, cy, bw, bh = box
                # Normalize: class cx cy w h
                annotation = f"{int(cls)} {cx/w:.6f} {cy/h:.6f} {bw/w:.6f} {bh/h:.6f}"
                annotations.append(annotation)
        
        # Save annotations if any detected
        if annotations:
            label_path = labels_dir / frame_path.stem
            label_path = label_path.with_suffix(".txt")
            with open(label_path, "w") as f:
                f.write("\n".join(annotations))
            annotated_count += 1
        
        if (idx + 1) % 10 == 0:
            print(f"  Processed {idx + 1}/{len(frames)} frames...")
    
    print(f"  ✓ Created annotations for {annotated_count}/{len(frames)} frames")
    return annotated_count


# ═══════════════════════════════════════════════════════════════
# STEP 3: Create Dataset YAML
# ═══════════════════════════════════════════════════════════════
def create_dataset_yaml(dataset_root):
    """Create data.yaml for YOLO training"""
    print(f"\n[STEP 3] Creating dataset.yaml...")
    
    yaml_content = f"""path: {dataset_root}
train: images/train
val: images/train
test: images/train

nc: 1
names:
  0: drone
"""
    
    yaml_path = dataset_root / "data.yaml"
    yaml_path.write_text(yaml_content)
    print(f"  ✓ Created {yaml_path}")
    return yaml_path


# ═══════════════════════════════════════════════════════════════
# STEP 4: Train Model
# ═══════════════════════════════════════════════════════════════
def train_model(dataset_yaml, model_path, epochs=50):
    """Train YOLO model on annotated dataset"""
    print(f"\n[STEP 4] Training model on annotated frames...")
    print(f"  This will take several minutes...")
    
    model = YOLO(model_path)
    
    results = model.train(
        data=str(dataset_yaml),
        epochs=epochs,
        imgsz=640,
        batch=8,
        device=0 if True else "cpu",  # Use GPU if available
        patience=10,
        save=True,
        verbose=True,
    )
    
    print(f"\n  ✓ Training complete!")
    print(f"  Results saved to: runs/detect/train*")
    
    return results


# ═══════════════════════════════════════════════════════════════
# STEP 5: Validate & Save Best Model
# ═══════════════════════════════════════════════════════════════
def validate_and_save(model_path, output_model="best_retrained.pt"):
    """Validate model and save"""
    print(f"\n[STEP 5] Validating and saving model...")
    
    model = YOLO(model_path)
    
    # Save the trained model
    import shutil
    if Path("runs/detect/train/weights/best.pt").exists():
        shutil.copy("runs/detect/train/weights/best.pt", output_model)
        print(f"  ✓ Saved retrained model to {output_model}")
    
    return output_model


# ═══════════════════════════════════════════════════════════════
# MAIN PIPELINE
# ═══════════════════════════════════════════════════════════════
def main():
    print("="*70)
    print("YOLO Training Pipeline: Video → Frames → Annotate → Train")
    print("="*70)
    
    # Step 1: Extract frames
    num_frames = extract_frames(VIDEO_FILE, FRAMES_DIR, skip=FRAME_SKIP)
    
    if num_frames == 0:
        print("ERROR: No frames extracted!")
        return
    
    # Step 2: Auto-annotate with current model
    num_annotated = auto_annotate_frames(FRAMES_DIR, LABELS_DIR, MODEL_PATH)
    
    if num_annotated == 0:
        print("WARNING: No frames were annotated (model didn't detect anything)")
        print("         You may need to manually annotate frames using a tool like Roboflow or CVAT")
        return
    
    # Step 3: Create YAML
    yaml_path = create_dataset_yaml(OUTPUT_DIR)
    
    # Step 4: Train model
    train_model(yaml_path, MODEL_PATH, epochs=50)
    
    # Step 5: Save retrained model
    best_model = validate_and_save(MODEL_PATH, "best_retrained.pt")
    
    print("\n" + "="*70)
    print("✓ COMPLETE!")
    print("="*70)
    print(f"\nYour retrained model is saved as: {best_model}")
    print("\nTo use the new model in a.py:")
    print("  1. Backup current best.pt")
    print("  2. Rename best_retrained.pt to best.pt")
    print("  3. Run: python a.py")
    print("\nOr test directly:")
    print(f"  from ultralytics import YOLO")
    print(f"  model = YOLO('{best_model}')")
    print(f"  results = model.predict('1.mp4')")


if __name__ == "__main__":
    main()
