# Self-Training YOLO Detector

A YOLO-based drone detector that automatically improves itself from video. When YOLO misses or loses the drone, a KLT optical flow tracker steps in to follow it, saves those missed frames as new training labels, and fine-tunes the YOLO model so it learns to detect those cases next time.

---

## How the Self-Training Loop Works

1. **YOLO Detects the Drone**: YOLO runs on the video and detects the drone.
2. **KLT Tracker Takes Over on Misses**: When YOLO loses the drone, a Lucas–Kanade (KLT) optical flow tracker tracks the drone across the missed frames (validating the track so bad frames are skipped).
3. **Auto-Label & Buffer**: The tracked frames are saved as new labeled training samples (with manual drawing available via `C` if needed).
4. **Fine-Tune in the Background**: Once enough new samples are collected (default: 10), the model fine-tunes on them in the background—mixing in past samples from `replay_buffer/` so it doesn't forget earlier detections—and updates `best.pt` after a quick sanity check.

---

## Files

| File | Description |
| :--- | :--- |
| [`a.py`](a.py) | Main real-time detection and online self-training script (YOLO + KLT tracking + background fine-tuning). |
| [`test.py`](test.py) | Evaluates `best.pt` on `1.mp4`, prints detection metrics, and saves the annotated output to [`final.mp4`](final.mp4). |
| [`finetune_video.py`](finetune_video.py) | Simpler video fine-tuning script: uses YOLO, falls back to KLT when missed, prompts manual box drawing if lost, then fine-tunes. |
| [`train_on_video.py`](train_on_video.py) | Extracts frames from a video, auto-annotates them with `best.pt`, and retrains the model. |
| [`create_dataset_from_video.py`](create_dataset_from_video.py) | Uses `yolov8l-obb.pt` to auto-label video frames into a train/val OBB dataset and trains `best.pt`. |

---

## Quick Start

### 1. Install Dependencies
```bash
pip install ultralytics opencv-python numpy torch albumentations
```

### 2. Run
Set `VIDEO_FILE` and `MODEL_PATH` at the top of [`a.py`](a.py), then run:
```bash
python a.py
```

### Controls (`a.py`)
- **`P`** — Pause / resume
- **`C`** — Manually draw a box (`[` / `]` to rotate, `ENTER` to save)
- **`T`** — Train immediately on buffered samples
- **`U`** — Undo / roll back to the previous model checkpoint
- **`D`** — Toggle detection overlays
- **`R`** — Reset KLT tracker
- **`ESC`** — Quit and view session summary

---

## Results (`test.py` on `1.mp4`)

| Model | Frames Detected | Average Confidence | Output Video |
| :--- | :--- | :--- | :--- |
| `best.pt` | `1148 / 1597` (`71.9%`) | `0.631` | `best.mp4` |
| `best1.pt` | `1461 / 1597` (`91.5%`) | `0.621` | `best1.mp4` |
| `best2.pt` | `1261 / 1597` (`79.0%`) | `0.685` | `best2.mp4` |
| `last.pt` | `1497 / 1597` (`93.7%`) | `0.629` | `last.mp4` |
