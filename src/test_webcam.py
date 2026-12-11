import sys
import time
from datetime import datetime
from pathlib import Path
import cv2
from infer_cpu import LocalFaceLivenessPipeline

root = Path(__file__).resolve().parent.parent
pipe = LocalFaceLivenessPipeline(root)

source = sys.argv[1] if len(sys.argv) > 1 else 0
cam_idx = int(source) if str(source).isdigit() else source

cap = cv2.VideoCapture(cam_idx)
if not cap.isOpened():
    print(f"Cannot open video source: {source}")
    sys.exit(1)

snap_dir = root / "results" / "webcam_snapshots"
snap_dir.mkdir(parents=True, exist_ok=True)

live_thresh = pipe.cfg.get("liveness_threshold", 0.697)
frame_count = 0
saved_files = []
start_t = time.perf_counter()

print("Controls: 's' = save snapshot for report | 'q' = quit")
while True:
    ok, frame = cap.read()
    if not ok or frame is None:
        break

    frame_count += 1
    h, w = frame.shape[:2]
    pipe.detector.setInputSize((w, h))
    _, faces = pipe.detector.detect(frame)

    last_score = None
    last_live = None

    if faces is not None and len(faces) > 0:
        for f in faces:
            x, y, bw, bh = f[:4].astype(int)
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(w, x + bw), min(h, y + bh)
            if x2 > x1 and y2 > y1:
                crop = frame[y1:y2, x1:x2]
                score = pipe.predict_liveness(crop)
                is_live = score >= live_thresh
                last_score = score
                last_live = is_live
                color = (0, 200, 0) if is_live else (0, 0, 255)
                label = f"{'LIVE' if is_live else 'SPOOF/LOW'} ({score:.2f})"
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

    elapsed = max(time.perf_counter() - start_t, 1e-6)
    fps = frame_count / elapsed
    cv2.putText(frame, f"FPS: {fps:.2f} | [s] Save [q] Quit", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

    cv2.imshow("Face Liveness Webcam Test", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("s"):
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        tag = f"live_{last_score:.2f}" if last_live is True else (f"low_{last_score:.2f}" if last_score is not None else "frame")
        out_path = snap_dir / f"snap_{len(saved_files)+1:02d}_{ts}_{tag}.jpg"
        cv2.imwrite(str(out_path), frame)
        saved_files.append(str(out_path))
        print(f"Saved snapshot: {out_path}")
    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
total_time = max(time.perf_counter() - start_t, 1e-6)
avg_fps = frame_count / total_time
print(f"Processed {frame_count} frames in {total_time:.2f}s | Avg FPS: {avg_fps:.2f}")
print(f"Saved snapshots ({len(saved_files)}): {saved_files}")
