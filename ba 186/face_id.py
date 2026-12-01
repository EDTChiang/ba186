"""
Webcam face-ID matcher (1:N) against a local folder of ID photos.

Stack: OpenCV only (YuNet detector + SFace recognizer). CPU-fast, no dlib/CMake.

Setup:
    pip install opencv-python numpy

Folder layout (put it next to this script):
    ids/
        Ethan Chiang - 2024XXXX.jpg     <- file name = "Name - ID number"
        Maria Santos - 2023YYYY.png
        Juan Dela Cruz - 2022ZZZZ/      <- or a sub-folder named the same way,
            front.jpg                      with several photos of that person
            left.jpg

Run:
    1. python -m pip install --upgrade pip
    python -m pip install --only-binary :all: opencv-python numpy

    2. python -c "import cv2; print(cv2.__version__)"
    python face_id.py   
(press q or ESC to quit, r to rebuild the gallery)
"""
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

# ----------------------------- settings ------------------------------------
GALLERY_DIR = Path("ids")
CACHE_FILE = Path(".gallery_cache.npz")
MODEL_DIR = Path("models")
CAM_INDEX = 0

DETECT_SIZE = (320, 240)   # detection runs on a downscaled frame for speed
MATCH_THRESHOLD = 0.45     # cosine similarity; SFace default is 0.363. Higher = stricter
MARGIN = 0.05              # best match must beat the runner-up (other ID) by this much
CONFIRM_FRAMES = 2         # consecutive frames that must agree before showing "MATCH"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
BASE = "https://github.com/opencv/opencv_zoo/raw/main/models/"
MODELS = {
    "det": ("face_detection_yunet_2023mar.onnx",
            BASE + "face_detection_yunet/face_detection_yunet_2023mar.onnx"),
    "rec": ("face_recognition_sface_2021dec.onnx",
            BASE + "face_recognition_sface/face_recognition_sface_2021dec.onnx"),
}
# ---------------------------------------------------------------------------


def ensure_models():
    MODEL_DIR.mkdir(exist_ok=True)
    paths = {}
    for key, (name, url) in MODELS.items():
        p = MODEL_DIR / name
        if not p.exists() or p.stat().st_size < 100_000:
            print(f"Downloading {name} ...")
            urllib.request.urlretrieve(url, p)
        paths[key] = str(p)
    return paths


def embed(recognizer, img, face_row):
    """Aligned, L2-normalised 128-d embedding for one detected face."""
    aligned = recognizer.alignCrop(img, face_row)
    f = recognizer.feature(aligned).flatten().astype(np.float32)
    return f / (np.linalg.norm(f) + 1e-9)


def label_of(path: Path) -> str:
    return path.parent.name if path.parent != GALLERY_DIR else path.stem


def parse_label(label: str):
    """'Ethan Chiang - 2024XXXX' -> ('Ethan Chiang', '2024XXXX')."""
    if " - " in label:
        name, id_no = label.rsplit(" - ", 1)
        return name.strip(), id_no.strip()
    return label.strip(), ""


def build_gallery(detector, recognizer, force=False):
    """Returns (embeddings [N,128], labels [N]). Cached; only rebuilt when files change."""
    if not GALLERY_DIR.exists():
        sys.exit(f"Folder '{GALLERY_DIR}' not found. Create it and add ID photos.")

    files = sorted(p for p in GALLERY_DIR.rglob("*") if p.suffix.lower() in IMG_EXTS)
    if not files:
        sys.exit(f"No images found in '{GALLERY_DIR}'.")
    sig = np.array([f"{p}|{p.stat().st_mtime_ns}|{p.stat().st_size}" for p in files])

    if CACHE_FILE.exists() and not force:
        data = np.load(CACHE_FILE, allow_pickle=False)
        if np.array_equal(data["sig"], sig):
            print(f"Loaded {len(data['labels'])} cached face(s).")
            return data["emb"], data["labels"]

    embs, labels = [], []
    for p in files:
        img = cv2.imread(str(p))
        if img is None:
            print(f"  skip (unreadable): {p}")
            continue
        h, w = img.shape[:2]
        s = 640 / max(h, w)
        if s < 1:
            img = cv2.resize(img, (int(w * s), int(h * s)))
            h, w = img.shape[:2]
        detector.setInputSize((w, h))
        _, faces = detector.detect(img)
        if faces is None:
            print(f"  skip (no face found): {p}")
            continue
        face = max(faces, key=lambda r: r[2] * r[3])  # largest face
        embs.append(embed(recognizer, img, face))
        labels.append(label_of(p))

    if not embs:
        sys.exit("No usable faces in the gallery.")
    emb = np.vstack(embs).astype(np.float32)
    lab = np.array(labels)
    np.savez(CACHE_FILE, sig=sig, emb=emb, labels=lab)
    print(f"Enrolled {len(lab)} face(s) for {len(set(labels))} ID(s).")
    return emb, lab


def best_match(gallery, labels, e):
    """One matrix-vector product scores the face against the WHOLE gallery at once."""
    sims = gallery @ e
    i = int(np.argmax(sims))
    best = float(sims[i])
    others = sims[labels != labels[i]]
    second = float(others.max()) if others.size else -1.0
    ok = best >= MATCH_THRESHOLD and (best - second) >= MARGIN
    return labels[i], best, ok


def open_camera():
    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW) if sys.platform == "win32" \
        else cv2.VideoCapture(CAM_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # always the freshest frame
    if not cap.isOpened():
        sys.exit("Could not open webcam. Try another CAM_INDEX.")
    return cap


def main():
    paths = ensure_models()
    detector = cv2.FaceDetectorYN.create(paths["det"], "", DETECT_SIZE,
                                         score_threshold=0.85, nms_threshold=0.3, top_k=10)
    recognizer = cv2.FaceRecognizerSF.create(paths["rec"], "")
    gallery, labels = build_gallery(detector, recognizer)

    cap = open_camera()
    streaks = {}                 # face index -> (label, consecutive count)
    fps, t_prev = 0.0, time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        H, W = frame.shape[:2]
        sx, sy = W / DETECT_SIZE[0], H / DETECT_SIZE[1]

        small = cv2.resize(frame, DETECT_SIZE)
        detector.setInputSize(DETECT_SIZE)
        _, faces = detector.detect(small)

        if faces is not None:
            for idx, f in enumerate(faces):
                f = f.copy()
                f[0:14:2] *= sx      # x, w, and landmark x's -> full-frame coords
                f[1:14:2] *= sy      # y, h, and landmark y's
                x, y, w, h = map(int, f[:4])

                label, score, matched = best_match(gallery, labels, embed(recognizer, frame, f))
                prev_label, count = streaks.get(idx, (None, 0))
                count = count + 1 if (matched and label == prev_label) else (1 if matched else 0)
                streaks[idx] = (label if matched else None, count)

                confirmed = matched and count >= CONFIRM_FRAMES
                color = (0, 200, 0) if confirmed else (0, 0, 220)   # green = match, red = unknown

                # frame around the face
                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3)

                # banner directly UNDER the face: name, ID number, score
                lines = ["Unknown"]
                if confirmed:
                    name, id_no = parse_label(label)
                    lines = [name] + ([f"ID: {id_no}"] if id_no else [])
                lines.append(f"score {score:.2f}")

                font, scale, thick, pad = cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2, 6
                sizes = [cv2.getTextSize(t, font, scale, thick)[0] for t in lines]
                line_h = max(s[1] for s in sizes) + pad
                bw = max(max(s[0] for s in sizes) + 2 * pad, w)
                bh = line_h * len(lines) + pad
                bx = max(0, min(x, W - bw))
                by = min(y + h, H - bh)
                cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), color, -1)
                for k, t in enumerate(lines):
                    cv2.putText(frame, t, (bx + pad, by + line_h * (k + 1)),
                                font, scale, (255, 255, 255), thick)
        else:
            streaks.clear()

        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6))
        t_prev = now
        cv2.putText(frame, f"{fps:.0f} FPS", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.imshow("Face ID", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("r"):
            gallery, labels = build_gallery(detector, recognizer, force=True)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()