"""
╔══════════════════════════════════════════════════════════════╗
║   🔍  Face Recognition / Detection AI System                 ║
║   Engine: OpenCV LBPH / Eigenface / Fisherface recognizer    ║
║   No internet, no heavy ML frameworks — 100% offline         ║
╚══════════════════════════════════════════════════════════════╝

  Controls (inside the video window):
    Q  — Quit
    R  — Register a new face (look at camera, type name in terminal)
    T  — Train the recognizer on all registered faces
    C  — Clear face database + retrain
    S  — Save screenshot
    M  — Cycle recognizer mode (LBPH → Eigenface → Fisherface)
    +  — Increase confidence threshold (more lenient)
    -  — Decrease confidence threshold (stricter)
"""

import sys
# Force UTF-8 output on Windows (avoids cp1252 encoding errors)
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import cv2

import numpy as np
import os
import json
import time
from pathlib import Path
from datetime import datetime

# ════════════════════════════════════════════════════════════
#  Configuration
# ════════════════════════════════════════════════════════════
KNOWN_FACES_DIR = Path("known_faces")   # Store reference face crops
DB_FILE         = Path("face_db.json")  # Name ↔ label index mapping
MODEL_FILE      = Path("face_model.yml")# Trained recognizer weights

CAMERA_INDEX     = 0
FRAME_W, FRAME_H = 1280, 720
SCALE_FACTOR     = 0.5      # Detection scale-down for speed

# Recognition settings
RECOGNIZER_MODES = ["LBPH", "Eigenface", "Fisherface"]
MODE_IDX         = 0        # Start with LBPH (most robust)
CONFIDENCE_LIMIT = 80.0     # Lower confidence = better match in OpenCV
                             # 0–80 = recognised, 80+ = unknown
IMG_SIZE         = (128, 128)  # Face crops resized to this before training

# ── Colors (BGR) ─────────────────────────────────────────────
CLR_KNOWN   = (50,  230,  80)
CLR_UNKNOWN = (30,   60, 255)
CLR_INFO    = (50,  220, 255)
CLR_HUD_BG  = (15,   15,  15)
CLR_HINT    = (130, 130, 130)
CLR_WARN    = (40,  190, 255)


# ════════════════════════════════════════════════════════════
#  Database Helpers
# ════════════════════════════════════════════════════════════
def load_db() -> dict:
    if DB_FILE.exists():
        with open(DB_FILE) as f:
            return json.load(f)
    return {}          # {"Alice": 0, "Bob": 1, …}

def save_db(db: dict):
    with open(DB_FILE, "w") as f:
        json.dump(db, f, indent=2)

def label_to_name(db: dict) -> dict:
    """Return reverse mapping {label_int → name}."""
    return {v: k for k, v in db.items()}


# ════════════════════════════════════════════════════════════
#  Face Detector (Haar Cascade — built into OpenCV)
# ════════════════════════════════════════════════════════════
def load_detector():
    # Try local file first (OpenCV 5 no longer bundles cascade XMLs)
    local_path = Path("haarcascade_frontalface_default.xml")
    if local_path.exists():
        cascade_path = str(local_path)
    else:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    det = cv2.CascadeClassifier(cascade_path)
    if det.empty():
        raise RuntimeError(
            "Haar cascade not found.\n"
            "Run this to download it (once):\n"
            "  python -c \"import urllib.request; urllib.request.urlretrieve("
            "'https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades"
            "/haarcascade_frontalface_default.xml', 'haarcascade_frontalface_default.xml')\""
        )
    return det

def detect_faces(gray: np.ndarray, detector) -> list:
    """Return list of (x, y, w, h) bounding boxes."""
    eq    = cv2.equalizeHist(gray)
    faces = detector.detectMultiScale(eq, scaleFactor=1.1,
                                      minNeighbors=5, minSize=(50, 50))
    return list(faces) if len(faces) > 0 else []


# ════════════════════════════════════════════════════════════
#  Recognizer Factory
# ════════════════════════════════════════════════════════════
def create_recognizer(mode: str):
    if mode == "LBPH":
        return cv2.face.LBPHFaceRecognizer_create(
            radius=1, neighbors=8, grid_x=8, grid_y=8, threshold=CONFIDENCE_LIMIT
        )
    elif mode == "Eigenface":
        return cv2.face.EigenFaceRecognizer_create(threshold=CONFIDENCE_LIMIT)
    else:  # Fisherface
        return cv2.face.FisherFaceRecognizer_create(threshold=CONFIDENCE_LIMIT)


# ════════════════════════════════════════════════════════════
#  Training
# ════════════════════════════════════════════════════════════
def collect_training_data(db: dict) -> tuple:
    """Read all saved face images and return (images[], labels[])."""
    images, labels = [], []
    label_map = {name: idx for idx, name in enumerate(sorted(db.keys()))}

    for name in label_map:
        person_dir = KNOWN_FACES_DIR / name
        if not person_dir.is_dir():
            continue
        for img_path in sorted(person_dir.glob("*.jpg")):
            img  = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img  = cv2.resize(img, IMG_SIZE)
            img  = cv2.equalizeHist(img)
            images.append(img)
            labels.append(label_map[name])

    return images, labels, label_map


def train_recognizer(mode: str, db: dict):
    """Train the selected recognizer and save to disk. Returns recognizer or None."""
    images, labels, label_map = collect_training_data(db)

    if not images:
        print("[!] No training images found. Register faces first (press R).")
        return None, {}

    n_classes = len(set(labels))

    # Eigenface & Fisherface need ≥ 2 samples per class if > 1 class
    if mode in ("Eigenface", "Fisherface") and n_classes < 2:
        print(f"[!] {mode} requires at least 2 registered people. "
              "Using LBPH instead.")
        mode = "LBPH"

    recognizer = create_recognizer(mode)
    try:
        recognizer.train(images, np.array(labels))
        recognizer.save(str(MODEL_FILE))
        print(f"[✔] Trained {mode} on {len(images)} image(s) "
              f"({n_classes} person(s)). Model saved.")
        return recognizer, label_map
    except Exception as e:
        print(f"[✗] Training failed: {e}")
        return None, {}


def load_trained_model(mode: str, db: dict):
    """Load a previously saved model from disk."""
    if not MODEL_FILE.exists():
        return None, {}
    _, _, label_map = collect_training_data(db)
    recognizer = create_recognizer(mode)
    try:
        recognizer.read(str(MODEL_FILE))
        print(f"[✔] Loaded saved model ({MODEL_FILE}).")
        return recognizer, label_map
    except Exception:
        return None, {}


# ════════════════════════════════════════════════════════════
#  Face Registration
# ════════════════════════════════════════════════════════════
N_CAPTURE_SAMPLES = 15   # Number of frames to capture per person

def register_face(cap, detector, db: dict) -> tuple[bool, str, dict]:
    """
    Capture N face samples from webcam, save them, update DB.
    Returns (success, message, updated_db).
    """
    print("\n  [i] Position your face clearly in frame.")
    name = input("  Enter name for this face: ").strip()
    if not name:
        return False, "Cancelled (empty name)", db

    save_dir = KNOWN_FACES_DIR / name
    save_dir.mkdir(parents=True, exist_ok=True)

    # Count existing samples to avoid overwriting
    existing = len(list(save_dir.glob("*.jpg")))
    captured = 0
    attempts = 0

    print(f"  [▶] Capturing {N_CAPTURE_SAMPLES} samples for '{name}' — look at camera…")
    while captured < N_CAPTURE_SAMPLES and attempts < 120:
        ret, frame = cap.read()
        if not ret:
            continue
        attempts += 1

        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detect_faces(gray, detector)

        # Show live feedback
        disp = frame.copy()
        for (x, y, w, h) in faces:
            cv2.rectangle(disp, (x, y), (x+w, y+h), CLR_WARN, 2)
        cv2.putText(disp,
                    f"Capturing: {captured}/{N_CAPTURE_SAMPLES}   Keep still!",
                    (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, CLR_WARN, 2)
        cv2.imshow("Face Recognition AI  —  Press Q to Quit", disp)
        cv2.waitKey(1)

        if len(faces) == 0:
            continue

        # Pick largest face
        areas = [w_ * h_ for (x_, y_, w_, h_) in faces]
        i     = int(np.argmax(areas))
        x, y, w, h = faces[i]

        # Pad crop
        pad    = int(0.15 * min(w, h))
        fh, fw = frame.shape[:2]
        x1 = max(0, x - pad); y1 = max(0, y - pad)
        x2 = min(fw, x+w+pad); y2 = min(fh, y+h+pad)

        face_gray = gray[y1:y2, x1:x2]
        face_gray = cv2.resize(face_gray, IMG_SIZE)
        face_gray = cv2.equalizeHist(face_gray)

        # Save with augmentation (flip for extra data)
        idx  = existing + captured
        cv2.imwrite(str(save_dir / f"{idx:03d}.jpg"), face_gray)
        flipped = cv2.flip(face_gray, 1)
        cv2.imwrite(str(save_dir / f"{idx:03d}_flip.jpg"), flipped)

        captured += 1
        time.sleep(0.05)   # slight pause between captures

    if captured == 0:
        return False, f"No face detected for '{name}'", db

    # Update DB
    db = load_db()
    if name not in db:
        db[name] = len(db)
    save_db(db)

    return True, f"Registered '{name}' with {captured} samples", db


# ════════════════════════════════════════════════════════════
#  Drawing Utilities
# ════════════════════════════════════════════════════════════
def draw_face_box(frame, x, y, w, h, name, confidence, color, trained):
    left, top, right, bottom = x, y, x+w, y+h

    # Subtle translucent fill
    ov = frame.copy()
    cv2.rectangle(ov, (left, top), (right, bottom), color, -1)
    cv2.addWeighted(ov, 0.08, frame, 0.92, 0, frame)

    # Border
    cv2.rectangle(frame, (left, top), (right, bottom), color, 2)

    # Corner accents
    cl, th = 22, 3
    for (cx, cy, dx, dy) in [(left, top, 1, 1), (right, top, -1, 1),
                              (left, bottom, 1, -1), (right, bottom, -1, -1)]:
        cv2.line(frame, (cx, cy), (cx + dx*cl, cy), color, th)
        cv2.line(frame, (cx, cy), (cx, cy + dy*cl), color, th)

    # Label pill
    if not trained:
        text = "  [Train needed]  "
    elif name == "Unknown":
        text = f"  Unknown  "
    else:
        pct  = max(0.0, 1.0 - confidence / CONFIDENCE_LIMIT)
        text = f"  {name}   {pct:.0%}  "

    font, fs = cv2.FONT_HERSHEY_SIMPLEX, 0.6
    (tw, th2), _ = cv2.getTextSize(text, font, fs, 2)
    cv2.rectangle(frame, (left, top - th2 - 14), (left + tw + 4, top), color, -1)
    cv2.putText(frame, text, (left + 3, top - 5), font, fs, (10, 10, 10), 2, cv2.LINE_AA)


def draw_hud(frame, fps, face_count, mode, confidence_limit, reg_count, trained):
    h, w   = frame.shape[:2]
    font   = cv2.FONT_HERSHEY_SIMPLEX

    ov = frame.copy()
    cv2.rectangle(ov, (0, 0), (w, 50), CLR_HUD_BG, -1)
    cv2.addWeighted(ov, 0.75, frame, 0.25, 0, frame)

    status = "✔ Ready" if trained else "⚠ Not trained"
    items = [
        f"FPS {fps:4.1f}",
        f"Faces: {face_count}",
        f"Mode: {mode}",
        f"Threshold: {confidence_limit:.0f}",
        f"People: {reg_count}",
        f"Model: {status}",
    ]
    x = 12
    for item in items:
        cv2.putText(frame, item, (x, 32), font, 0.58, CLR_INFO, 2, cv2.LINE_AA)
        (tw, _), _ = cv2.getTextSize(item, font, 0.58, 2)
        x += tw + 24

    hint = "Q Quit   R Register   T Train   C Clear   S Screenshot   M Mode   +/- Threshold"
    cv2.putText(frame, hint, (10, h - 10), font, 0.41, CLR_HINT, 1, cv2.LINE_AA)


# ════════════════════════════════════════════════════════════
#  Main Application
# ════════════════════════════════════════════════════════════
def main():
    global MODE_IDX, CONFIDENCE_LIMIT

    print("\n" + "=" * 62)
    print("   [AI] Face Recognition / Detection System - Starting...")
    print("   Engine: OpenCV LBPH / Eigenface / Fisherface (offline)")
    print("=" * 62 + "\n")

    KNOWN_FACES_DIR.mkdir(exist_ok=True)
    detector  = load_detector()
    db        = load_db()

    # Try loading a previously trained model
    mode        = RECOGNIZER_MODES[MODE_IDX]
    recognizer, label_map = load_trained_model(mode, db)
    trained     = recognizer is not None
    # label_map is {name -> idx}, so reverse it to {idx -> name}
    id_to_name  = {v: k for k, v in label_map.items()}

    if not trained:
        print("[i] No trained model found. Register faces (R) then train (T).")
    else:
        print(f"[i] Ready — {len(db)} person(s) registered.")

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"[✗] Cannot open camera (index={CAMERA_INDEX}).")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  FRAME_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_H)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)

    print("[>] Camera open. Controls: Q Quit  R Register  T Train  M Mode  S Screenshot\n")

    prev_time    = time.time()
    screenshot_n = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.05)
            continue

        now       = time.time()
        fps       = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now

        # ── Detect faces ────────────────────────────────────────
        small  = cv2.resize(frame, (0, 0), fx=SCALE_FACTOR, fy=SCALE_FACTOR)
        gray_s = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        faces  = detect_faces(gray_s, detector)

        # Scale coords back
        faces = [(int(x/SCALE_FACTOR), int(y/SCALE_FACTOR),
                  int(w/SCALE_FACTOR), int(h/SCALE_FACTOR))
                 for (x, y, w, h) in faces]

        # ── Recognise each face ─────────────────────────────────
        gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_full = cv2.equalizeHist(gray_full)

        for (x, y, w, h) in faces:
            name       = "Unknown"
            confidence = CONFIDENCE_LIMIT
            color      = CLR_UNKNOWN

            if trained:
                fh, fw = frame.shape[:2]
                x1 = max(0, x); y1 = max(0, y)
                x2 = min(fw, x+w); y2 = min(fh, y+h)
                face_roi = gray_full[y1:y2, x1:x2]
                if face_roi.size > 0:
                    face_roi = cv2.resize(face_roi, IMG_SIZE)
                    try:
                        label, conf = recognizer.predict(face_roi)
                        if conf < CONFIDENCE_LIMIT:
                            name       = id_to_name.get(label, "Unknown")
                            confidence = conf
                            color      = CLR_KNOWN
                        else:
                            name       = "Unknown"
                            confidence = conf
                    except Exception:
                        pass

            draw_face_box(frame, x, y, w, h, name, confidence, color, trained)

        # ── HUD ─────────────────────────────────────────────────
        draw_hud(frame, fps, len(faces), RECOGNIZER_MODES[MODE_IDX],
                 CONFIDENCE_LIMIT, len(db), trained)

        cv2.imshow("Face Recognition AI  —  Press Q to Quit", frame)

        # ── Key handling ─────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            print("\n[✔] Exiting.")
            break

        elif key == ord('r'):
            ok, msg, db = register_face(cap, detector, db)
            print(f"\n    {'[✔]' if ok else '[✗]'} {msg}")
            if ok:
                print("    [i] Press T to train the recognizer on new data.")

        elif key == ord('t'):
            print("\n[…] Training recognizer…")
            mode = RECOGNIZER_MODES[MODE_IDX]
            recognizer, label_map = train_recognizer(mode, db)
            id_to_name = {v: k for k, v in label_map.items()}
            trained    = recognizer is not None
            if trained:
                recognizer.setThreshold(CONFIDENCE_LIMIT)

        elif key == ord('c'):
            import shutil
            if KNOWN_FACES_DIR.exists():
                shutil.rmtree(KNOWN_FACES_DIR)
            KNOWN_FACES_DIR.mkdir()
            DB_FILE.unlink(missing_ok=True)
            MODEL_FILE.unlink(missing_ok=True)
            db         = {}
            recognizer = None
            label_map  = {}
            id_to_name = {}
            trained    = False
            print("[✔] All face data cleared.")

        elif key == ord('m'):
            MODE_IDX   = (MODE_IDX + 1) % len(RECOGNIZER_MODES)
            mode       = RECOGNIZER_MODES[MODE_IDX]
            recognizer, label_map = train_recognizer(mode, db)
            id_to_name = {v: k for k, v in label_map.items()}
            trained    = recognizer is not None
            print(f"[i] Switched to {mode}")

        elif key == ord('s'):
            screenshot_n += 1
            ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
            path = f"screenshot_{ts}.jpg"
            cv2.imwrite(path, frame)
            print(f"[✔] Screenshot saved: {path}")

        elif key in (ord('+'), ord('=')):
            CONFIDENCE_LIMIT = min(200.0, CONFIDENCE_LIMIT + 10.0)
            if trained:
                recognizer.setThreshold(CONFIDENCE_LIMIT)
            print(f"[i] Threshold → {CONFIDENCE_LIMIT:.0f} (more lenient)")

        elif key in (ord('-'), ord('_')):
            CONFIDENCE_LIMIT = max(20.0, CONFIDENCE_LIMIT - 10.0)
            if trained:
                recognizer.setThreshold(CONFIDENCE_LIMIT)
            print(f"[i] Threshold → {CONFIDENCE_LIMIT:.0f} (stricter)")

    cap.release()
    cv2.destroyAllWindows()
    print("[✔] Done.")


if __name__ == "__main__":
    main()
