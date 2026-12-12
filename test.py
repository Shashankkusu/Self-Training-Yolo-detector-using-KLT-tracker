import cv2
import numpy as np
import torch
from ultralytics import YOLO

MODEL_PATH = "best.pt"
VIDEO_PATH = "1.mp4"
OUTPUT_PATH = "final.mp4"
CONF = 0.4
IOU = 0.45
IMG_SIZE = 512


def evaluate_video(model, video_path, output_path):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open {video_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    win_name = f"YOLO Detection Check - {video_path}"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 960, 540)

    total_frames = 0
    detected_frames = 0
    confidences = []
    paused = False

    print(f"\n[INFO] Testing on: {video_path} -> saving to {output_path} (SPACE/P: pause, ESC: quit)")

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                break

            total_frames += 1
            results = model.predict(
                frame, conf=CONF, iou=IOU, imgsz=IMG_SIZE, verbose=False
            )[0]

            disp = frame.copy()
            s = frame.shape[0] / 540.0
            frame_confs = []

            # OBB detections
            if hasattr(results, "obb") and results.obb is not None and len(results.obb):
                boxes = results.obb.xyxyxyxy.cpu().numpy()
                confs = results.obb.conf.cpu().numpy()
                for box, conf in zip(boxes, confs):
                    frame_confs.append(float(conf))
                    pts = box.astype(int).reshape(-1, 1, 2)
                    cv2.polylines(disp, [pts], True, (0, 255, 255), max(1, int(2 * s)))
                    x, y = int(box[0][0]), int(box[0][1])
                    cv2.putText(
                        disp, f"drone {conf:.2f}", (x, max(15, y - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55 * s, (0, 255, 255), max(1, int(2 * s))
                    )

            # Standard axis-aligned detections
            elif hasattr(results, "boxes") and results.boxes is not None and len(results.boxes):
                boxes = results.boxes.xyxy.cpu().numpy()
                confs = results.boxes.conf.cpu().numpy()
                for box, conf in zip(boxes, confs):
                    frame_confs.append(float(conf))
                    x1, y1, x2, y2 = map(int, box)
                    cv2.rectangle(disp, (x1, y1), (x2, y2), (0, 255, 255), max(1, int(2 * s)))
                    cv2.putText(
                        disp, f"drone {conf:.2f}", (x1, max(15, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55 * s, (0, 255, 255), max(1, int(2 * s))
                    )

            if frame_confs:
                detected_frames += 1
                confidences.extend(frame_confs)

            det_rate = (detected_frames / total_frames) * 100.0
            status = f"Frame: {total_frames} | Detected: {detected_frames} ({det_rate:.1f}%)"
            cv2.putText(
                disp, status, (int(10 * s), int(28 * s)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7 * s, (0, 255, 0), max(1, int(2 * s))
            )
            writer.write(disp)
            cv2.imshow(win_name, disp)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC -> quit
            break
        elif key in (ord("p"), ord("P"), 32):  # P or SPACE -> pause/resume
            paused = not paused

    cap.release()
    writer.release()
    cv2.destroyWindow(win_name)

    det_rate = (detected_frames / total_frames * 100.0) if total_frames else 0.0
    avg_conf = float(np.mean(confidences)) if confidences else 0.0
    print(
        f"[SUMMARY] {video_path}: {detected_frames}/{total_frames} frames detected "
        f"({det_rate:.1f}%), avg conf = {avg_conf:.3f}"
    )
    print(f"[SAVED] Output video written to {output_path}")


def main():
    model = YOLO(MODEL_PATH)
    if torch.cuda.is_available():
        model.to("cuda")

    evaluate_video(model, VIDEO_PATH, OUTPUT_PATH)


if __name__ == "__main__":
    main()