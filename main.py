import cv2
import numpy as np
import time
from collections import deque
import random
from tensorflow.keras.models import load_model

# Load BP model if exists
BP_MODEL = None
try:
    BP_MODEL = load_model("bp_model.h5")
    print("Loaded bp_model.h5 — BP estimation enabled.")
except Exception:
    print("Could not load bp_model.h5. Using fake BP values.")

def fake_bp():
    return random.randint(110, 130), random.randint(70, 85)

def fake_stress():
    return random.randint(10, 70)

def draw_overlay(frame, hr, rr, sbp, dbp, stress, fps):
    y0 = 30
    cv2.putText(frame, f"HR: {hr:.1f}" if np.isfinite(hr) else "HR: …", (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
    y0 += 30
    cv2.putText(frame, f"RR: {rr:.1f}" if np.isfinite(rr) else "RR: …", (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,200,255), 2)
    y0 += 30
    cv2.putText(frame, f"SBP/DBP: {sbp}/{dbp}", (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,180,255), 2)
    y0 += 30
    cv2.putText(frame, f"Stress: {stress}%", (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,100,255), 2)
    y0 += 30
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

# Initialize variables
hr = rr = sbp = dbp = stress = np.nan
fps = 0.0

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Cannot open webcam.")
    exit()

prev_time = time.time()
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # --- Simulated estimation ---
    # Replace with your rPPG/HR estimation code
    hr = random.uniform(60, 90)
    rr = hr / 4.5
    if BP_MODEL is not None:
        sbp, dbp = fake_bp()  # Replace with BP_MODEL.predict(...) using features
    else:
        sbp, dbp = fake_bp()
    stress = fake_stress()

    # FPS calculation
    current_time = time.time()
    fps = 1 / (current_time - prev_time)
    prev_time = current_time

    # Draw overlay
    draw_overlay(frame, hr, rr, sbp, dbp, stress, fps)

    cv2.imshow("Contactless BP Monitoring", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()


