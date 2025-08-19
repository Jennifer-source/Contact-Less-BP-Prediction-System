import time
from collections import deque
from pathlib import Path
from datetime import datetime, timedelta
import sqlite3
import hashlib
import re
from typing import Tuple, List, Dict


import numpy as np
import streamlit as st
import cv2

# ============================== PAGE CONFIG ==================================
# NOTE: do not call any st.* before set_page_config
st.set_page_config(page_title="Blood Pressure Monitor", page_icon="🩺", layout="wide")

# =============================================================================
#                               CONSTANTS
# =============================================================================
DB_PATH = "users.db"
MODEL_PATH = Path("bp_model.h5")
LOCK_THRESHOLD = 3                 # failed attempts before lock
LOCK_WINDOW_MINUTES = 10           # lock duration
DEFAULT_MODEL_SIZE = (128, 128)    # fallback for CNN models

# =============================================================================
#                               DB / AUTH LAYER
# =============================================================================
@st.cache_resource
def get_conn():
    """
    Returns a shared sqlite connection and initializes required tables.
    This runs once per process thanks to Streamlit caching.
    """
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    # users table
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE,
            password_hash TEXT NOT NULL,
            role TEXT NOT NULL DEFAULT 'user',
            failed_attempts INTEGER NOT NULL DEFAULT 0,
            locked_until TIMESTAMP NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    # logins table
    conn.execute("""
        CREATE TABLE IF NOT EXISTS logins(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT NOT NULL,
            login_time TIMESTAMP NOT NULL
        )
    """)
    conn.commit()
    return conn

CONN = get_conn()

def _hash_pw(pw: str) -> str:
    """
    Hash a password with SHA256 (for demo only).
    In production, use bcrypt/argon2 + per-user salt.
    """
    return hashlib.sha256(pw.encode("utf-8")).hexdigest()

def _username_ok(u: str) -> bool:
    """Basic username validation."""
    return bool(re.fullmatch(r"[A-Za-z0-9_.-]{3,32}", u or ""))

def ensure_admin_exists():
    """
    Create a default admin if none exists.
    Username: admin / Password: admin123
    """
    cur = CONN.execute("SELECT 1 FROM users WHERE role='admin' LIMIT 1")
    if not cur.fetchone():
        try:
            CONN.execute(
                "INSERT INTO users (username, password_hash, role) VALUES (?, ?, 'admin')",
                ("admin", _hash_pw("admin123")),
            )
            CONN.commit()
        except sqlite3.IntegrityError:
            pass

ensure_admin_exists()

# -------------------------- USER CRUD / AUTH ---------------------------------
def register_user(username: str, password: str, role: str = "user") -> Tuple[bool, str]:
    if not _username_ok(username):
        return False, "Username must be 3–32 chars (letters, digits, _.-)."
    if not password or len(password) < 6:
        return False, "Password must be at least 6 characters."
    try:
        CONN.execute(
            "INSERT INTO users (username, password_hash, role) VALUES (?, ?, ?)",
            (username.strip(), _hash_pw(password), role),
        )
        CONN.commit()
        return True, "Registered successfully! Please login."
    except sqlite3.IntegrityError:
        return False, "Username already exists."
    except Exception as e:
        return False, f"Error: {e}"

def _is_locked(row) -> Tuple[bool, str]:
    """
    Given a users row (id, username, pw_hash, role, failed_attempts, locked_until, created_at),
    return (locked?, message).
    """
    locked_until = row[5]
    if locked_until is None:
        return False, ""
    try:
        # sqlite returns string or datetime depending on adapter; handle both
        if isinstance(locked_until, str):
            # Try parsing common formats
            try:
                ts = datetime.fromisoformat(locked_until)
            except ValueError:
                # fallback generic
                ts = datetime.strptime(locked_until, "%Y-%m-%d %H:%M:%S")
        else:
            ts = locked_until
        if datetime.now() < ts:
            mins = int((ts - datetime.now()).total_seconds() // 60) + 1
            return True, f"Account locked. Try again in ~{mins} minute(s)."
        else:
            # auto unlock
            CONN.execute("UPDATE users SET failed_attempts=0, locked_until=NULL WHERE id=?", (row[0],))
            CONN.commit()
            return False, ""
    except Exception:
        # if parse fails, assume locked for safety
        return True, "Account locked temporarily. Please try later."

def verify_login(username: str, password: str):
    cur = CONN.execute(
        "SELECT id, username, password_hash, role, failed_attempts, locked_until, created_at "
        "FROM users WHERE username = ?",
        (username.strip(),)
    )
    row = cur.fetchone()
    if not row:
        return None, "Invalid username or password."

    # check lock
    locked, msg = _is_locked(row)
    if locked:
        return None, msg

    # verify password
    if row[2] == _hash_pw(password):
        # reset fails
        CONN.execute("UPDATE users SET failed_attempts=0, locked_until=NULL WHERE id=?", (row[0],))
        CONN.commit()
        return {"id": row[0], "username": row[1], "role": row[3], "created_at": row[6]}, ""
    else:
        fails = row[4] + 1
        locked_until = None
        if fails >= LOCK_THRESHOLD:
            locked_until = datetime.now() + timedelta(minutes=LOCK_WINDOW_MINUTES)
            CONN.execute(
                "UPDATE users SET failed_attempts=?, locked_until=? WHERE id=?",
                (fails, locked_until, row[0])
            )
        else:
            CONN.execute(
                "UPDATE users SET failed_attempts=? WHERE id=?",
                (fails, row[0])
            )
        CONN.commit()
        if locked_until:
            return None, f"Too many attempts. Locked for {LOCK_WINDOW_MINUTES} minutes."
        return None, f"Invalid password. Attempts: {fails}/{LOCK_THRESHOLD}."

from typing import Tuple   # put this at the top if not already added
def change_password(username: str, old_pw: str, new_pw: str) -> Tuple[bool, str]:

    user, msg = verify_login(username, old_pw)
    if not user:
        return False, f"Current password incorrect. {msg}"
    if not new_pw or len(new_pw) < 6:
        return False, "New password must be at least 6 characters."
    CONN.execute("UPDATE users SET password_hash=? WHERE username=?", (_hash_pw(new_pw), username))
    CONN.commit()
    return True, "Password updated."

def admin_reset_password(target_username: str, new_pw: str) -> Tuple[bool, str]:
    if not new_pw or len(new_pw) < 6:
        return False, "New password must be at least 6 characters."
    cur = CONN.execute("SELECT id FROM users WHERE username=?", (target_username,))
    if not cur.fetchone():
        return False, "User not found."
    CONN.execute("UPDATE users SET password_hash=?, failed_attempts=0, locked_until=NULL WHERE username=?",
                 (_hash_pw(new_pw), target_username))
    CONN.commit()
    return True, "Password reset."

def record_login(username: str):
    CONN.execute("INSERT INTO logins (username, login_time) VALUES (?, ?)", (username, datetime.now()))
    CONN.commit()

def count_users() -> int:
    return CONN.execute("SELECT COUNT(*) FROM users").fetchone()[0]

def count_logins() -> int:
    return CONN.execute("SELECT COUNT(*) FROM logins").fetchone()[0]

def count_unique_logins() -> int:
    return CONN.execute("SELECT COUNT(DISTINCT username) FROM logins").fetchone()[0]

def latest_logins(limit: int = 10):
    cur = CONN.execute("SELECT username, login_time FROM logins ORDER BY login_time DESC LIMIT ?", (limit,))
    return cur.fetchall()

def list_users(limit: int = 200):
    cur = CONN.execute("SELECT id, username, role, failed_attempts, locked_until, created_at FROM users ORDER BY created_at DESC LIMIT ?", (limit,))
    return cur.fetchall()

def set_role(username: str, role: str) -> Tuple[bool, str]:
    if role not in ("user", "admin"):
        return False, "Invalid role."
    CONN.execute("UPDATE users SET role=? WHERE username=?", (role, username))
    CONN.commit()
    return True, f"Role updated to {role}."

def delete_user(username: str) -> Tuple[bool, str]:
    cur = CONN.execute("SELECT role FROM users WHERE username=?", (username,))
    row = cur.fetchone()
    if not row:
        return False, "User not found."
    if row[0] == "admin":
        return False, "Cannot delete an admin."
    CONN.execute("DELETE FROM users WHERE username=?", (username,))
    CONN.commit()
    return True, "User deleted."

# =============================================================================
#                               MODEL LOADING
# =============================================================================
model = None
model_info = "⚠ Model not loaded."
try:
    from keras.models import load_model
    if MODEL_PATH.exists():
        model = load_model(str(MODEL_PATH))
        model_info = f"✅ Model loaded. Input shape: {getattr(model, 'input_shape', 'unknown')}"
    else:
        model_info = "⚠ bp_model.h5 not found in current folder."
except Exception as e:
    model_info = f"⚠ Could not load bp_model.h5: {e}"

# =============================================================================
#                                   STATE
# =============================================================================
if "auth" not in st.session_state:
    st.session_state.auth = {"logged_in": False, "username": None, "role": None}

if "cap" not in st.session_state:
    st.session_state.cap = None
if "run" not in st.session_state:
    st.session_state.run = False
if "rows" not in st.session_state:
    st.session_state.rows = []

# model input size kept in session (prevents global assignment errors)
if "model_input_size" not in st.session_state:
    st.session_state.model_input_size = DEFAULT_MODEL_SIZE

# deques for smoothed display
for key, maxlen in [
    ("dq_sys", 600), ("dq_dia", 600), ("dq_hr", 600), ("dq_rr", 600), ("dq_str", 600)
]:
    if key not in st.session_state:
        st.session_state[key] = deque(maxlen=maxlen)

# rPPG buffers
if "rppg_vals" not in st.session_state:
    st.session_state.rppg_vals = deque(maxlen=1200)  # ~100 seconds @ 12 fps
if "rppg_ts" not in st.session_state:
    st.session_state.rppg_ts = deque(maxlen=1200)

# =============================================================================
#                                  SIDEBAR
# =============================================================================
st.sidebar.header("Controls")
st.sidebar.caption(model_info)

# Auth section
if st.session_state.auth["logged_in"]:
    st.sidebar.success(f"Logged in as **{st.session_state.auth['username']}** ({st.session_state.auth['role']})")
    if st.sidebar.button("Logout", use_container_width=True):
        # stop camera when logging out
        if st.session_state.cap is not None:
            try:
                st.session_state.cap.release()
            except:
                pass
        st.session_state.cap = None
        st.session_state.run = False
        st.session_state.auth = {"logged_in": False, "username": None, "role": None}
        st.rerun()
else:
    st.sidebar.info("Not logged in")

# Camera controls (only when logged in)
logged_in = st.session_state.auth["logged_in"]
camera_index = st.sidebar.number_input("Camera Index", min_value=0, value=0, step=1, disabled=not logged_in)
smoothing_window = st.sidebar.slider("Smoothing Window (frames)", 5, 200, 60, step=5, disabled=not logged_in)
frames_per_second = st.sidebar.slider("Target FPS (processing)", 5, 30, 12, step=1, disabled=not logged_in)
log_session = st.sidebar.checkbox("Log to session table", value=True, disabled=not logged_in)
start = st.sidebar.toggle("Start", value=False, disabled=not logged_in)

show_advanced = st.sidebar.checkbox("Show advanced", value=False, disabled=not logged_in)
if show_advanced:
    st.sidebar.caption("Advanced")
    ms = st.sidebar.text_input(
        "Model Input Size (WxH)",
        value=f"{st.session_state.model_input_size[0]}x{st.session_state.model_input_size[1]}"
    )
    try:
        w_str, h_str = ms.lower().split("x")
        st.session_state.model_input_size = (int(w_str.strip()), int(h_str.strip()))
    except Exception:
        st.sidebar.info("Keep format like: 128x128")

# =============================================================================
#                              HEADER (TOP AREA)
# =============================================================================
left, right = st.columns([1, 1])
with left:
    st.title("🩺 Contactless BP Prediction")
    st.caption("Webcam-based estimation. Sit still with good, even lighting. This is not a medical device.")
with right:
    status_color = "#16a34a" if start and logged_in else "#ef4444"
    st.markdown(
        f"<div style='text-align:right;margin-top:8px;'>"
        f"<span style='width:10px;height:10px;border-radius:50%;display:inline-block;"
        f"background:{status_color};margin-right:6px;'></span>"
        f"{'Streaming' if (start and logged_in) else 'Stopped'}</div>",
        unsafe_allow_html=True,
    )

# =============================================================================
#                              AUTHENTICATION UI
# =============================================================================
def auth_view():
    tab_login, tab_register = st.tabs(["Login", "Register"])

    with tab_login:
        st.subheader("Login")
        col1, col2 = st.columns(2)
        with col1:
            username = st.text_input("Username", key="login_username")
        with col2:
            password = st.text_input("Password", type="password", key="login_password")
        if st.button("Login", type="primary"):
            user, msg = verify_login(username, password)
            if user:
                st.session_state.auth = {"logged_in": True, "username": user["username"], "role": user["role"]}
                record_login(user["username"])
                st.success(f"Welcome {user['username']}!")
                st.rerun()
            else:
                st.error(msg or "Invalid username or password.")

        st.caption(
            "Tip: First-time admin? Try **admin / admin123** "
            "(then change password by creating a new admin and removing the default one in DB)."
        )

    with tab_register:
        st.subheader("Register")
        rcol1, rcol2 = st.columns(2)
        with rcol1:
            new_username = st.text_input("New Username", key="reg_username")
        with rcol2:
            new_password = st.text_input("New Password", type="password", key="reg_password")

        # Allow creating an admin if an admin is logged in
        make_admin = False
        if st.session_state.auth["logged_in"] and st.session_state.auth["role"] == "admin":
            make_admin = st.toggle("Create as admin", value=False)

        if st.button("Create Account"):
            role = "admin" if make_admin else "user"
            ok, msg = register_user(new_username, new_password, role=role)
            if ok:
                st.success(msg)
            else:
                st.error(msg)

# =============================================================================
#                               ADMIN DASHBOARD
# =============================================================================
def admin_dashboard():
    st.subheader("📊 Admin Dashboard")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Total Registered Users", count_users())
    with c2:
        st.metric("Total Login Events", count_logins())
    with c3:
        st.metric("Unique Users Logged In", count_unique_logins())

    st.markdown("#### Latest Logins")
    rows = latest_logins(limit=12)
    if rows:
        st.table([{"Username": u, "Login Time": lt} for (u, lt) in rows])
    else:
        st.info("No logins yet.")

    st.markdown("#### Manage Users")
    users = list_users(limit=200)
    if not users:
        st.info("No users yet.")
        return

    # optional filter
    q = st.text_input("Search username", "")
    filtered = [r for r in users if q.lower() in r[1].lower()] if q else users

    for uid, uname, role, fails, locked_until, created in filtered:
        is_locked = False
        unlock_note = ""
        if locked_until:
            # simple display
            try:
                lock_dt = datetime.fromisoformat(locked_until) if isinstance(locked_until, str) else locked_until
                if datetime.now() < lock_dt:
                    is_locked = True
                    mins = int((lock_dt - datetime.now()).total_seconds() // 60) + 1
                    unlock_note = f" | 🔒 locked ~{mins}m"
            except Exception:
                is_locked = True
                unlock_note = " | 🔒 locked"

        colA, colB, colC, colD, colE = st.columns([3, 2, 2, 2, 3])
        with colA:
            st.write(f"**{uname}** ({role}) — created: {created}{unlock_note}")
        with colB:
            st.write(f"Failed attempts: {fails}")
        with colC:
            if role == "user":
                if st.button(f"Promote → admin", key=f"prom_{uid}"):
                    ok, msg = set_role(uname, "admin")
                    if ok:
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)
            else:
                if st.button(f"Demote → user", key=f"dem_{uid}"):
                    ok, msg = set_role(uname, "user")
                    if ok:
                        st.success(msg)
                        st.rerun()
                    else:
                        st.error(msg)
        with colD:
            if role != "admin":
                if st.button("🗑️ Delete", key=f"del_{uid}"):
                    ok, msg = delete_user(uname)
                    if ok:
                        st.warning(f"{uname} deleted.")
                        st.rerun()
                    else:
                        st.error(msg)
            else:
                st.caption("Admin protected")
        with colE:
            with st.popover("Reset Password"):
                newpw = st.text_input(f"New password for {uname}", type="password", key=f"np_{uid}")
                if st.button("Apply", key=f"np_btn_{uid}"):
                    ok, msg = admin_reset_password(uname, newpw)
                    if ok:
                        st.success(msg)
                    else:
                        st.error(msg)

# =============================================================================
#                        VITALS HELPERS & CAMERA PIPELINE
# =============================================================================
def smooth_push(deq, value, window):
    deq.append(value)
    if len(deq) < 2:
        return value
    return float(np.mean(list(deq)[-window:]))

def render_metrics(placeholders, vals):
    p1, p2, p3, p4, p5 = placeholders
    p1.metric("Systolic (mmHg)", f"{vals['sys']:.1f}" if np.isfinite(vals['sys']) else "—")
    p2.metric("Diastolic (mmHg)", f"{vals['dia']:.1f}" if np.isfinite(vals['dia']) else "—")
    p3.metric("Heart Rate (bpm)", f"{vals['hr']:.1f}" if np.isfinite(vals['hr']) else "—")
    p4.metric("Resp Rate (rpm)", f"{vals['rr']:.1f}" if np.isfinite(vals['rr']) else "—")
    p5.metric("Stress (%)", f"{vals['stress']:.1f}" if np.isfinite(vals['stress']) else "—")

def extract_features_from_frame(frame_bgr):
    """Minimal 2-feature placeholder if your BP model expects (None,2)."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    mean_val = np.mean(gray) / 255.0
    std_val = np.std(gray) / 255.0
    return np.array([[mean_val, std_val]], dtype=np.float32)

def try_predict_bp(frame_bgr):
    """Return (sys, dia) or (nan, nan) if model unavailable."""
    if model is None:
        return (np.nan, np.nan)
    try:
        input_shape = getattr(model, "input_shape", None)
        # If 2-feature model (N,2)
        if isinstance(input_shape, (list, tuple)) and len(input_shape) == 2 and input_shape[1] == 2:
            features = extract_features_from_frame(frame_bgr)
            preds = model.predict(features, verbose=0)
        else:
            w, h = st.session_state.model_input_size
            img = cv2.resize(frame_bgr, (w, h))
            img = img.astype("float32") / 255.0
            img = np.expand_dims(img, axis=0)
            preds = model.predict(img, verbose=0)
        preds = np.array(preds).reshape(-1)
        if preds.size >= 2:
            return float(preds[0]), float(preds[1])
        return (np.nan, np.nan)
    except Exception as e:
        st.warning(f"Prediction error: {e}")
        return (np.nan, np.nan)

# Face detection
face_cascade = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"))

def get_forehead_roi(frame_bgr, face_box):
    """Return a small forehead ROI (x,y,w,h) inside the detected face box."""
    x, y, w, h = face_box
    fx = int(x + 0.25 * w)
    fy = int(y + 0.15 * h)
    fw = int(0.5 * w)
    fh = int(0.18 * h)
    return (fx, fy, fw, fh)

def update_rppg_signal(frame_bgr, timestamp):
    """Detect face, extract forehead green intensity, push to buffers."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80))
    if len(faces) == 0:
        return None, None
    # pick the largest face
    areas = [w*h for (x,y,w,h) in faces]
    face = faces[int(np.argmax(areas))]
    fx, fy, fw, fh = get_forehead_roi(frame_bgr, face)
    fx = max(0, fx); fy = max(0, fy)
    fx2 = min(frame_bgr.shape[1], fx + fw)
    fy2 = min(frame_bgr.shape[0], fy + fh)
    roi = frame_bgr[fy:fy2, fx:fx2]
    if roi.size == 0:
        return face, None
    green = roi[:, :, 1]
    val = float(np.mean(green))
    st.session_state.rppg_vals.append(val)
    st.session_state.rppg_ts.append(timestamp)
    return face, (fx, fy, fw, fh)

def _detrend(sig):
    sig = np.asarray(sig, dtype=np.float32)
    if sig.size < 3:
        return sig
    t = np.arange(sig.size, dtype=np.float32)
    A = np.vstack([t, np.ones_like(t)]).T
    try:
        m, c = np.linalg.lstsq(A, sig, rcond=None)[0]
        trend = m * t + c
        return sig - trend
    except Exception:
        return sig - np.mean(sig)

def estimate_hr_rr_stress(fs_target=30.0, win_seconds_hr=12.0, win_seconds_rr=20.0):
    """
    Estimate HR (bpm), RR (rpm), Stress (%) from rPPG buffer via FFT peaks.
    """
    ts = np.array(st.session_state.rppg_ts, dtype=np.float64)
    vs = np.array(st.session_state.rppg_vals, dtype=np.float32)
    if ts.size < 30:
        return (np.nan, np.nan, np.nan)

    # windows
    t_now = ts[-1]
    mask_hr = ts >= (t_now - win_seconds_hr)
    t_hr = ts[mask_hr]; v_hr = vs[mask_hr]
    mask_rr = ts >= (t_now - win_seconds_rr)
    t_rr = ts[mask_rr]; v_rr = vs[mask_rr]

    def _estimate(vt, tt, band_low, band_high, unit_scale):
        if tt.size < 10:
            return np.nan, None
        t0, t1 = tt[0], tt[-1]
        dur = t1 - t0
        if dur <= 0:
            return np.nan, None
        n_samples = max(int(dur * fs_target), 32)
        t_uniform = np.linspace(t0, t1, n_samples, endpoint=False)
        v_uniform = np.interp(t_uniform, tt, vt)
        v_uniform = _detrend(v_uniform)
        v_uniform = (v_uniform - np.mean(v_uniform)) / (np.std(v_uniform) + 1e-8)

        N = v_uniform.size
        freqs = np.fft.rfftfreq(N, d=1.0 / fs_target)
        spectrum = np.abs(np.fft.rfft(v_uniform))

        band = (freqs >= band_low) & (freqs <= band_high)
        if not np.any(band):
            return np.nan, (freqs, spectrum)
        f_band = freqs[band]; s_band = spectrum[band]
        if s_band.size == 0:
            return np.nan, (freqs, spectrum)
        peak_idx = int(np.argmax(s_band))
        f_peak = float(f_band[peak_idx])
        return f_peak * unit_scale, (freqs, spectrum)

    hr_bpm, spec_hr = _estimate(v_hr, t_hr, 0.7, 3.0, 60.0)   # 42–180 bpm
    rr_rpm, spec_rr = _estimate(v_rr, t_rr, 0.1, 0.5, 60.0)   # 6–30 rpm

    stress_pct = np.nan
    try:
        if spec_hr is not None:
            freqs, spectrum = spec_hr
            sp = spectrum / (np.sum(spectrum) + 1e-8)
            def band_power(lo, hi):
                m = (freqs >= lo) & (freqs <= hi)
                if not np.any(m):
                    return 0.0
                return float(np.sum(sp[m]))
            lf = band_power(0.2, 0.4)
            hf = band_power(0.1, 0.2)
            ratio = lf / (hf + 1e-6)
            stress_pct = np.clip(50.0 * ratio, 0.0, 100.0)
            if np.isfinite(hr_bpm):
                stress_pct = np.clip(stress_pct + max(0.0, (hr_bpm - 85.0) * 0.6), 0.0, 100.0)
    except Exception:
        stress_pct = np.nan

    return (hr_bpm, rr_rpm, stress_pct)

def stop_camera():
    if st.session_state.cap is not None:
        try:
            st.session_state.cap.release()
        except:
            pass
    st.session_state.cap = None
    st.session_state.run = False

def start_camera(index: int):
    stop_camera()
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    st.session_state.cap = cap
    st.session_state.run = True

# =============================================================================
#                                LAYOUT SHELL
# =============================================================================
if not st.session_state.auth["logged_in"]:
    st.info("Please login or register to access the Vitals Dashboard.")
    auth_view()
else:
    # Tabs for logged-in users
    if st.session_state.auth["role"] == "admin":
        tab_overview, tab_sessions, tab_profile, tab_admin = st.tabs(["Overview", "Sessions", "Profile", "Admin"])
    else:
        tab_overview, tab_sessions, tab_profile = st.tabs(["Overview", "Sessions", "Profile"])
        tab_admin = None

    # Main layout: preview + metrics
    preview_col, metrics_col = st.columns([1.35, 0.65])
    with preview_col:
        frame_placeholder = st.empty()
        tip_box = st.empty()
    with metrics_col:
        st.subheader("Key Metrics")
        m1, m2 = st.columns(2)
        m3, m4 = st.columns(2)
        m5 = st.container()
        m1_placeholder, m2_placeholder = m1.empty(), m2.empty()
        m3_placeholder, m4_placeholder = m3.empty(), m4.empty()
        m5_placeholder = m5.empty()
        metric_placeholders = (m1_placeholder, m2_placeholder, m3_placeholder, m4_placeholder, m5_placeholder)

    st.markdown("---")

    with tab_overview:
        st.markdown(
            """
            *How to use*
            1. Toggle *Start* in the sidebar.
            2. Keep your face centered and steady; ensure bright, even lighting.
            3. Watch metrics update in real-time.

            HR & Resp are computed from an rPPG signal on your forehead region; BP comes from your model if present.
            """
        )

    with tab_sessions:
        st.subheader("Session Log")
        if st.session_state.rows:
            import pandas as pd
            df = pd.DataFrame(st.session_state.rows)
            st.dataframe(df, use_container_width=True, height=280)
            csv_bytes = df.to_csv(index=False).encode("utf-8")
            st.download_button("Download CSV", data=csv_bytes, file_name="bp_session_log.csv", mime="text/csv")
        else:
            st.info("No rows yet. Enable logging and start the stream.")

    with tab_profile:
        st.subheader("👤 Profile")
        st.write(f"Username: **{st.session_state.auth['username']}**")
        st.write(f"Role: **{st.session_state.auth['role']}**")
        st.divider()
        st.markdown("**Change Password**")
        cp1, cp2, cp3 = st.columns(3)
        with cp1:
            old_pw = st.text_input("Current Password", type="password", key="cp_old")
        with cp2:
            new_pw = st.text_input("New Password", type="password", key="cp_new")
        with cp3:
            if st.button("Update Password"):
                ok, msg = change_password(st.session_state.auth["username"], old_pw, new_pw)
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)

    if tab_admin is not None:
        with tab_admin:
            admin_dashboard()

    # ---------------------------- CAMERA CONTROL ------------------------------
    if start and not st.session_state.run:
        start_camera(camera_index)
    elif not start and st.session_state.run:
        stop_camera()

    # ------------------------------ MAIN LOOP --------------------------------
    if st.session_state.run and st.session_state.cap is not None:
        wait_time = 1.0 / max(frames_per_second, 1)
        tip_box.caption("Tip: Keep your face steady; avoid big head movements. Use bright, even light.")

        while st.session_state.run:
            ok, frame = st.session_state.cap.read()
            if not ok:
                st.error("Webcam not available.")
                stop_camera()
                break

            # rPPG update first (uses face)
            t_now = time.time()
            face_box, roi_box = update_rppg_signal(frame, t_now)

            # draw guides
            draw = frame.copy()
            if face_box is not None:
                x, y, w, h = face_box
                cv2.rectangle(draw, (x, y), (x+w, y+h), (0, 255, 0), 2)
            if roi_box is not None:
                fx, fy, fw, fh = roi_box
                cv2.rectangle(draw, (fx, fy), (fx+fw, fy+fh), (255, 0, 0), 2)

            frame_placeholder.image(draw, channels="BGR", use_container_width=True)

            # --- PREDICTIONS ---
            sys_raw, dia_raw = try_predict_bp(frame)  # BP from model
            hr_raw, rr_raw, stress_raw = estimate_hr_rr_stress(
                fs_target=float(frames_per_second),
                win_seconds_hr=12.0,
                win_seconds_rr=20.0
            )

            # Smooth for display
            sys_s = smooth_push(st.session_state.dq_sys, sys_raw, smoothing_window)
            dia_s = smooth_push(st.session_state.dq_dia, dia_raw, smoothing_window)
            hr_s  = smooth_push(st.session_state.dq_hr,  hr_raw,  smoothing_window)
            rr_s  = smooth_push(st.session_state.dq_rr,  rr_raw,  smoothing_window)
            str_s = smooth_push(st.session_state.dq_str, stress_raw, smoothing_window)

            display_vals = {"sys": sys_s, "dia": dia_s, "hr": hr_s, "rr": rr_s, "stress": str_s}
            render_metrics(metric_placeholders, display_vals)

            # logging
            if log_session:
                st.session_state.rows.append({
                    "t": t_now,
                    "systolic": sys_raw,
                    "diastolic": dia_raw,
                    "hr": hr_raw,
                    "rr": rr_raw,
                    "stress": stress_raw,
                })

            time.sleep(wait_time)

    # stopped state
    if not st.session_state.run:
        try:
            frame_placeholder.info("Toggle *Start* in the sidebar to begin streaming.")
            tip_box.empty()
        except Exception:
            pass

