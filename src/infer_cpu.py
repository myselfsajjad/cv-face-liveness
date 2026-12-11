import json
import time
from pathlib import Path
import cv2
import joblib
import numpy as np
import onnxruntime as ort


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = a.reshape(-1).astype(np.float32)
    b = b.reshape(-1).astype(np.float32)
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
    return float(np.dot(a, b) / denom)


def preprocess_cnn_crop(bgr_crop: np.ndarray, size: int = 224) -> np.ndarray:
    rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    normed = (resized - mean) / std
    chw = np.transpose(normed, (2, 0, 1))
    return np.expand_dims(chw, axis=0)


def compute_fft_ratio(bgr_crop: np.ndarray, radius_ratio: float = 0.25) -> float:
    gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY).astype(np.float32)
    f = np.fft.fftshift(np.fft.fft2(gray))
    mag = np.log1p(np.abs(f))
    h, w = gray.shape
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    dist = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2)
    max_r = min(cy, cx) * radius_ratio
    high_freq = mag[dist >= max_r].mean() if np.any(dist >= max_r) else 0.0
    total_freq = mag.mean() + 1e-8
    return float(high_freq / total_freq)


def extract_live_probability(cnn_out: np.ndarray) -> float:
    arr = np.asarray(cnn_out, dtype=np.float32).reshape(-1)
    if arr.size == 1:
        val = float(arr[0])
        if val < 0.0 or val > 1.0:
            return float(1.0 / (1.0 + np.exp(-val)))
        return val
    if arr.size >= 2:
        # Take positive/live class probability (softmax if logits)
        mx = np.max(arr)
        exps = np.exp(arr - mx)
        probs = exps / np.sum(exps)
        return float(probs[-1])
    return 0.0


class LocalFaceLivenessPipeline:
    def __init__(self, project_root: Path):
        self.models_dir = project_root / "models"
        with open(self.models_dir / "config.json", "r", encoding="utf-8") as f:
            self.cfg = json.load(f)

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 4
        providers = ["CPUExecutionProvider"]

        self.cnn_sess = ort.InferenceSession(
            str(self.models_dir / "liveness_cnn.onnx"),
            sess_options=sess_opts,
            providers=providers,
        )
        self.cnn_input_name = self.cnn_sess.get_inputs()[0].name
        self.cnn_out_shape = self.cnn_sess.get_outputs()[0].shape

        self.arcface_sess = ort.InferenceSession(
            str(self.models_dir / "w600k_r50.onnx"),
            sess_options=sess_opts,
            providers=providers,
        )
        self.arcface_input_name = self.arcface_sess.get_inputs()[0].name

        self.scaler = joblib.load(self.models_dir / "scaler.joblib")
        self.svm = joblib.load(self.models_dir / "lbp_svm.joblib")
        self.fusion = joblib.load(self.models_dir / "fusion_logreg.joblib")

        w, h = self.cfg.get("kiosk_resolution", [640, 480])
        self.detector = cv2.FaceDetectorYN.create(
            str(self.models_dir / "face_detection_yunet_2023mar.onnx"),
            "",
            (w, h),
            score_threshold=0.6,
            nms_threshold=0.3,
            top_k=5,
        )

    def predict_liveness(self, bgr_crop: np.ndarray, svm_feature_vec: np.ndarray | None = None) -> float:
        cnn_inp = preprocess_cnn_crop(bgr_crop)
        cnn_out = self.cnn_sess.run(None, {self.cnn_input_name: cnn_inp})[0]
        cnn_score = extract_live_probability(cnn_out)

        fft_val = compute_fft_ratio(bgr_crop, self.cfg.get("fft_radius_ratio", 0.25))

        if svm_feature_vec is not None:
            scaled = self.scaler.transform(svm_feature_vec.reshape(1, -1))
            svm_score = float(self.svm.predict_proba(scaled)[0, 1])
        else:
            svm_score = cnn_score

        fusion_input = np.array([[cnn_score, svm_score, fft_val]], dtype=np.float32)
        if hasattr(self.fusion, "predict_proba"):
            return float(self.fusion.predict_proba(fusion_input)[0, 1])

        f_cfg = self.cfg.get("fusion", {})
        logit = (
            f_cfg.get("intercept", 0.0)
            + f_cfg.get("coef_cnn", 0.0) * cnn_score
            + f_cfg.get("coef_svm", 0.0) * svm_score
            + f_cfg.get("coef_fft", 0.0) * fft_val
        )
        return float(1.0 / (1.0 + np.exp(-logit)))

    def benchmark_fps(self, num_frames: int = 50) -> float:
        w, h = self.cfg.get("kiosk_resolution", [640, 480])
        dummy_frame = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
        dummy_crop = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)

        _ = self.detector.detect(dummy_frame)
        _ = self.predict_liveness(dummy_crop)

        t0 = time.perf_counter()
        for _ in range(num_frames):
            _ = self.detector.detect(dummy_frame)
            _ = self.predict_liveness(dummy_crop)
        elapsed = time.perf_counter() - t0
        return num_frames / max(elapsed, 1e-8)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    pipe = LocalFaceLivenessPipeline(root)
    fps = pipe.benchmark_fps(num_frames=50)
    print(f"CNN output shape: {pipe.cnn_out_shape}")
    print(f"Loaded config threshold: {pipe.cfg.get('liveness_threshold')}")
    print(f"Target min CPU FPS: {pipe.cfg.get('target_min_cpu_fps')}")
    print(f"Measured dummy pipeline FPS: {fps:.2f}")
