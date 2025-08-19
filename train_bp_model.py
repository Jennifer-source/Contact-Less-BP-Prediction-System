import cv2
import numpy as np
import time
from collections import deque
from scipy.signal import butter, filtfilt
import random  # for stress level
from tensorflow.keras.models import load_model

# ----------------------------
# Load trained BP model
# ----------------------------
BP_MODEL = None
try:
    BP_MODEL = load_model("bp_model.h5")
    print("Loaded bp_model.h5 — real BP estimation enabled.")
except Exception as e:
    print("Could not load bp_model.h5. Using fake BP values.")
    print("Error:", e)
    BP_MODEL = None

# ----------------------------
# Helper functions
# ----------------------------
def bandpass_filter(signal: np.ndarray, fs: float, low: float, high: float) -> np.ndarray:
    if fs <= 0 or len(signal) < 5:
        return signal
    nyq = 0.5 * fs
    low_n = max(0.0001, low / nyq)
    high_n = min(0.9999, high / nyq)
    b, a = butter(3, [low_n, high_n], btype='band')
    return filtfilt(b, a, signal)

def estimate_hr(g_trace: np.ndarray, ts: np.ndarray) -> float:
    if len(g_trace) < 64 or len(ts) < 64:
        return float('nan')
    dt = np.diff(ts)
    dt = dt[(dt > 0) & (dt < 0.5)]
    if len(dt) < 10:
        return float('nan')
    fs = 1.0 / np.median(dt)
    x = g_trace - np.mean(g_trace)
    x = bandpass_filter(x, fs, 0.7, 4.0)
    n = len(x)
    freqs = np.fft.rfftfreq(n, d=1.0/fs)
    spec = np.abs(np.fft.rfft(x))
    mask = (freqs >= 0.7) & (freqs <= 4.0)
    if not np.any(mask):
        return float('nan')
    peak_idx = np.argmax(spec[mask])
    peak_freq = freqs[mask][peak_idx]
    bpm = float(peak_freq * 60.0)
    if bpm < 40 or bpm > 200:
        return float('nan')
    return bpm

def naive_rr_from_hr(hr_bpm: float) -> float:
    if not np.isfinite(hr_bpm):
        return float('nan')
    rr = max(8.0, min(30.0, hr_bpm / 4.5))
    return float(rr)

def estimate_bp_from_features(hr_bpm: float, rr_bpm: float) -> tuple:
    if BP_MODEL is not None and np.isfinite(hr_bpm) and np.isfinite(rr_bpm):
        x = np.array([[hr_bpm, rr_bpm]], dtype=np.float32)
        try:
            y = BP_MODEL.predict(x, verbose=0)
            sbp, dbp = float(y[0, 0]), float(y[0, 1])
            return sbp, dbp
        except Exception:
            pass
    return float('nan'), float('nan')

def fake_stress():
    return random.randint(10, 70)

def forehead_roi(face_rect):
    x, y, w, h = face_rect
    fx = int(x + 0.3 * w)
    fw = int(0.4 * w)
    fy = int(y + 0.18 * h)
    fh = int(0.15 * h)
    return fx, fy, fw, fh

def draw_overlay(frame, face_rect, hr, rr, sbp, dbp, stress_level, fps):
    h, w = frame.shape[:2]
    if face_rect is not None:
        x, y, fw, fh = face_rect
        cv2.rectangle(frame, (x, y), (x+fw, y+fh), (0, 255, 0), 2)
        fx, fy, fw2, fh2 = forehead_roi(face_rect)
        cv2.rectangle(frame, (fx, fy), (fx+fw2, fy+fh2), (0, 200, 255), 2)
    y0 = 28
    for text, val, color in [("FPS", fps, (255,255,255)), 
                             ("HR", hr, (0,255,0)), 
                             ("RR", rr, (0,200,255)), 
                             ("SBP/DBP", sbp, dbp), 
                             ("Stress", stress_level, (0,100,255))]:
        if text == "SBP/DBP":
            display = f"{sbp:.0f}/{dbp:.0f}" if np.isfinite(sbp) and np.isfinite(dbp) else "…"
        else:
            display = f"{val:.1f}" if np.isfinite(val) else "…"
        cv2.putText(frame, f"{text}: {display}", (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color if text!="SBP/DBP" else (0,180,255), 2)
        y0 += 24
    cv2.putText(frame, "Contactless BP Monitoring", (10, h-12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128,128,128), 1)

# ----------------------------
# Main loop
# ----------------------------
def main():
    print("Starting Contactless BP Monitoring...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot access webcam.")
        return
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    g_buffer = deque(maxlen=600)
    t_buffer = deque(maxlen=600)
    last_estimate_time = 0

    while True:
        t0 = time.time()
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(120,120))
        face_rect = max(faces, key=lambda r: r[2]*r[3]) if len(faces)>0 else None

        if face_rect is not None:
            fx, fy, fw, fh = forehead_roi(face_rect)
            fx, fy = max(0, fx), max(0, fy)
            fw, fh = max(1, fw), max(1, fh)
            roi = frame[fy:fy+fh, fx:fx+fw]
            g_mean = float(np.mean(roi[:, :, 1]))
            g_buffer.append(g_mean)
            t_buffer.append(time.time())

        # Estimate vitals every 1.5s
        hr = rr = sbp = dbp = float('nan')
        stress_level = fake_stress()
        if (time.time() - last_estimate_time) > 1.5 and len(g_buffer) > 100:
            last_estimate_time = time.time()
            try:
                g_trace = np.array(g_buffer, dtype=np.float64)
                ts = np.array(t_buffer, dtype=np.float64)
                t_now = ts[-1]
                mask = ts > (t_now - 20)
                g_trace, ts = g_trace[mask], ts[mask]
                hr = estimate_hr(g_trace, ts)
                rr = naive_rr_from_hr(hr)
                sbp, dbp = estimate_bp_from_features(hr, rr)
            except Exception as e:
                print("Estimation error:", e)

        # FPS
        fps = 1.0 / (time.time() - t0)
        draw_overlay(frame, face_rect, hr, rr, sbp, dbp, stress_level, fps)
        cv2.imshow("Contactless BP Monitoring", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

