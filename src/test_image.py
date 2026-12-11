import sys
from pathlib import Path
import cv2
from infer_cpu import LocalFaceLivenessPipeline

root = Path(__file__).resolve().parent.parent
pipe = LocalFaceLivenessPipeline(root)

img_path = Path(sys.argv[1]) if len(sys.argv) > 1 else (root / "data" / "demo.jpg")
img = cv2.imread(str(img_path))
if img is None:
    print(f"Image not found: {img_path}")
    sys.exit(1)

h, w = img.shape[:2]
pipe.detector.setInputSize((w, h))
_, faces = pipe.detector.detect(img)
face_count = 0 if faces is None else len(faces)
print(f"Image: {img_path.name} ({w}x{h}) | Detected faces: {face_count}")

if face_count > 0:
    x, y, bw, bh = faces[0][:4].astype(int)
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(w, x + bw), min(h, y + bh)
    crop = img[y1:y2, x1:x2]
    live_score = pipe.predict_liveness(crop)
    live_thresh = pipe.cfg.get("liveness_threshold", 0.697)
    print(f"Liveness score: {live_score:.4f} | Threshold: {live_thresh:.4f} | Live pass: {live_score >= live_thresh}")
