import os
import time
import math
import ctypes
from ctypes import wintypes
from collections import deque
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import pyautogui
import numpy as np
from pynput import keyboard

# --- TUNING SETTINGS ---
CAMERA_INDEX = 1                # External USB webcam
DEFAULT_AIM_HAND = "Right"      # "Right" = Right box aims, Left box clicks/scrolls | "Left" = Left box aims, Right box clicks/scrolls
MULTI_MONITOR_MODE = "switch"   # "switch" = full precision per monitor (Action Hand Fist or F10 hops screens)
                                # "span"   = continuous cursor across all monitors at once
INVERT_Y = False                # False = pushing hand forward moves cursor up (top-down camera)
INVERT_SCROLL = False           # False = Action Hand peace sign UP scrolls UP, DOWN scrolls DOWN
AUTO_CENTER_ON_START = True     # Automatically centers each box on its respective hand on startup
PROTECT_CAMERA_WINDOW = True    # Prevents virtual mouse clicks from locking/freezing the OpenCV preview window

# Keyboard / Mouse Mode & Multi-Monitor Hotkeys (Work globally from any active window)
TOGGLE_HOTKEY = "<f8>"              # Global hotkey to toggle Mouse <-> Keyboard Mode
ALT_HOTKEY = "<ctrl>+<alt>+m"
SWAP_HANDS_HOTKEY = "<f9>"          # Global hotkey to swap which hand moves vs. clicks/scrolls
SWITCH_MONITOR_HOTKEY = "<f10>"     # Global hotkey to hop cursor to the next monitor (in "switch" mode)

ACTION_FIST_HOP_TIME = 0.35         # Hold ONLY Action Hand in a fist for 0.35s to hop monitors
ACTION_FIST_HOP_COOLDOWN = 0.90     # Cooldown after hopping monitors
BOTH_FIST_KBD_TIME = 0.45           # Hold BOTH hands in a fist for 0.45s to toggle Mouse <-> Keyboard Mode
FIST_TOGGLE_COOLDOWN = 1.00         # Cooldown after toggling Keyboard Mode
AUTO_ALT_TAB_ON_KEYBOARD_MODE = True  # Automatically switches focus off OpenCV window so keyboard types immediately

# Dual Control Zones (Press 'c' to center boxes | 's'/F9 swap hands | 'm' span/switch | '['/']' resize Aim Box)
KNUCKLE_WEIGHT = 0.72       # 72% Knuckle Midpoint (5 & 9) for wrist-pivoted aiming
WRIST_WEIGHT = 0.14         # 14% Wrist (0)
THUMB_BASE_WEIGHT = 0.14    # 14% Thumb Base / CMC (1)

# Aim Box Dimensions & Default Offset (Base single-monitor size; auto-scales in "span" mode)
BASE_AIM_BOX_W = 172
BASE_AIM_BOX_H = 86
AIM_OFFSET_X = 140 if DEFAULT_AIM_HAND == "Right" else -140
AIM_OFFSET_Y = 0

# Action / Click Box Dimensions & Default Offset
ACTION_BOX_W = 152
ACTION_BOX_H = 110
ACTION_OFFSET_X = -140 if DEFAULT_AIM_HAND == "Right" else 140
ACTION_OFFSET_Y = 0

# Asymmetric Downward Reach + Travel Curve (Aim Box)
DOWNWARD_REACH_MULT = 1.40
PRECISION_POWER_X = 1.60
PRECISION_POWER_Y = 1.38
CORNER_BOOST_X = 1.22
CORNER_BOOST_Y = 1.24
EDGE_OVERSHOOT = 1.05

# Smooth Travel + Hover Lock
ONE_EURO_MIN_CUTOFF = 0.17
ONE_EURO_BETA = 0.062
MIN_TARGET_ALPHA = 0.25
MAX_TARGET_ALPHA = 0.75
VELOCITY_LEAD_SEC = 0.007

LOCK_RADIUS = 6.0
BREAKOUT_RADIUS = 9.0
SLOW_GLIDE_ALPHA = 0.22
FAST_GLIDE_ALPHA = 0.82
GLIDE_RAMP_DIST = 120.0

# Single-Hand Fallback Pre-Tap Brake
PRE_TAP_BRAKE_RATIO = 0.84
TAP_BRAKE_FACTOR = 0.25

# Occlusion-Resistant Fist & Draped-Hand Pose Thresholds (Action Box Hand)
FIST_CURL_MAX_ANGLE = 112.0
FIST_TIP_MCP_MAX_RATIO = 0.72
RELAXED_INDEX_MIN_ANGLE = 85.0
RIGHT_CLICK_CURL_DIFF = 22.0

# Thumb Tip (4) to Index Middle Joint / PIP (6) Tap Settings (Action Box Hand)
THUMB_INDEX_PIP_DIST = 0.68
THUMB_RELEASE_MARGIN = 0.14
TAP_CONFIRM_FRAMES = 2
DRAG_HOLD_TIME = 0.35
MAX_DRAG_DURATION = 12.0
TAP_COOLDOWN = 0.15
REWIND_SECONDS = 0.12

# Peace-Sign Scroll Settings (Action Box Hand: Index + Middle up, Pinky curled; Aim Hand stays still)
SCROLL_ENTER_ANGLE = 118.0
SCROLL_EXIT_ANGLE = 104.0
SCROLL_PINKY_MAX_ANGLE = 135.0
SCROLL_ENTER_FRAMES = 2
SCROLL_DEADZONE_PX = 6.0        # Tighter deadzone for effortless peace-sign up/down response
SCROLL_BASE_NOTCHES = 1.0       # 1.0 notch = 120 Windows WHEEL_DELTA units right outside deadzone
SCROLL_SPEED_MULT = 0.12        # Smooth acceleration in notches per pixel past deadzone
SCROLL_PULSE_INTERVAL = 0.040   # 25 Hz native SendInput wheel ticks for fluid browser scrolling
HSCROLL_ENABLED = True
ENABLE_SCROLL_MIDDLE_CLICK = False  # Disabled so curling ring/pinky for peace sign never triggers browser autoscroll arrows
MIDDLE_PINCH_DIST = 26

pyautogui.PAUSE = 0
pyautogui.FAILSAFE = False

WINDOW_TITLE = "Virtual Hand Mouse"
aim_on_right = (DEFAULT_AIM_HAND.strip().lower() == "right")

# Windows SendInput structures for hardware-identical wheel scrolling (no middle-click autoscroll arrows)
INPUT_MOUSE = 0
MOUSEEVENTF_WHEEL = 0x0800
MOUSEEVENTF_HWHEEL = 0x01000
WHEEL_DELTA = 120
GA_ROOT = 2

ULONG_PTR = ctypes.c_uint64 if ctypes.sizeof(ctypes.c_void_p) == 8 else ctypes.c_uint32


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ULONG_PTR),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT)]


class INPUT(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [
        ("type", wintypes.DWORD),
        ("u", _INPUT_UNION),
    ]


def is_cursor_over_camera_window(x, y):
    """Returns True if (x, y) is over the OpenCV preview window so synthetic clicks never freeze its UI loop."""
    if not PROTECT_CAMERA_WINDOW or os.name != "nt":
        return False
    try:
        user32 = ctypes.windll.user32
        pt = wintypes.POINT(int(x), int(y))
        hwnd = user32.WindowFromPoint(pt)
        if not hwnd:
            return False
        root_hwnd = user32.GetAncestor(hwnd, GA_ROOT) or hwnd
        for check_hwnd in (hwnd, root_hwnd):
            length = user32.GetWindowTextLengthW(check_hwnd)
            if length > 0:
                buf = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(check_hwnd, buf, length + 1)
                if WINDOW_TITLE in buf.value:
                    return True
    except Exception:
        pass
    return False


def send_native_scroll(vertical_units=0, horizontal_units=0):
    """Injects hardware-identical Windows SendInput wheel events without touching cursor position or middle-click."""
    if os.name == "nt":
        events = []
        if vertical_units != 0:
            inp_v = INPUT(
                type=INPUT_MOUSE,
                mi=MOUSEINPUT(
                    dx=0,
                    dy=0,
                    mouseData=wintypes.DWORD(int(vertical_units) & 0xFFFFFFFF),
                    dwFlags=MOUSEEVENTF_WHEEL,
                    time=0,
                    dwExtraInfo=0,
                ),
            )
            events.append(inp_v)
        if horizontal_units != 0:
            inp_h = INPUT(
                type=INPUT_MOUSE,
                mi=MOUSEINPUT(
                    dx=0,
                    dy=0,
                    mouseData=wintypes.DWORD(int(horizontal_units) & 0xFFFFFFFF),
                    dwFlags=MOUSEEVENTF_HWHEEL,
                    time=0,
                    dwExtraInfo=0,
                ),
            )
            events.append(inp_h)
        if events:
            arr = (INPUT * len(events))(*events)
            ctypes.windll.user32.SendInput(len(events), arr, ctypes.sizeof(INPUT))
    else:
        if vertical_units != 0:
            pyautogui.scroll(int(vertical_units))
        if horizontal_units != 0:
            pyautogui.hscroll(int(horizontal_units))


# --- MULTI-MONITOR ENUMERATION (WINDOWS) ---
def get_monitors():
    """Returns list of monitor rects [(left, top, right, bottom), ...] sorted left-to-right."""
    monitors = []
    if os.name == "nt":
        try:
            user32 = ctypes.windll.user32
            user32.SetProcessDPIAware()
            MONITORENUMPROC = ctypes.WINFUNCTYPE(
                wintypes.BOOL, wintypes.HMONITOR, wintypes.HDC, ctypes.POINTER(wintypes.RECT), wintypes.LPARAM
            )

            def _callback(hMonitor, hdcMonitor, lprcMonitor, dwData):
                r = lprcMonitor.contents
                monitors.append((int(r.left), int(r.top), int(r.right), int(r.bottom)))
                return True

            user32.EnumDisplayMonitors(0, 0, MONITORENUMPROC(_callback), 0)
        except Exception:
            pass

    if not monitors:
        sw, sh = pyautogui.size()
        monitors = [(0, 0, sw, sh)]

    monitors.sort(key=lambda m: (m[0], m[1]))
    return monitors


monitors = get_monitors()
active_monitor_idx = 0
for i, (ml, mt, mr, mb) in enumerate(monitors):
    if ml <= 0 < mr and mt <= 0 < mb:
        active_monitor_idx = i
        break


def get_active_bounds():
    """Returns (left, top, right, bottom, box_w, box_h) for the current multi-monitor mode."""
    if MULTI_MONITOR_MODE == "span" and len(monitors) > 1:
        min_x = min(m[0] for m in monitors)
        min_y = min(m[1] for m in monitors)
        max_x = max(m[2] for m in monitors)
        max_y = max(m[3] for m in monitors)
        span_scale = min(1.0 + 0.35 * (len(monitors) - 1), 1.65)
        return min_x, min_y, max_x, max_y, int(BASE_AIM_BOX_W * span_scale), BASE_AIM_BOX_H
    else:
        ml, mt, mr, mb = monitors[active_monitor_idx % len(monitors)]
        return ml, mt, mr, mb, BASE_AIM_BOX_W, BASE_AIM_BOX_H


# --- GLOBAL HOTKEY LISTENER ---
mouse_enabled = True
toggle_requested = False
swap_requested = False
monitor_hop_requested = False


def on_global_toggle():
    global toggle_requested
    toggle_requested = True


def on_global_swap():
    global swap_requested
    swap_requested = True


def on_global_monitor_hop():
    global monitor_hop_requested
    monitor_hop_requested = True


hotkey_listener = keyboard.GlobalHotKeys({
    TOGGLE_HOTKEY: on_global_toggle,
    ALT_HOTKEY: on_global_toggle,
    SWAP_HANDS_HOTKEY: on_global_swap,
    SWITCH_MONITOR_HOTKEY: on_global_monitor_hop
})
hotkey_listener.start()


def focus_previous_window_if_opencv_active():
    """If the OpenCV camera window currently has keyboard focus, Alt+Tab back to the user's app."""
    if not AUTO_ALT_TAB_ON_KEYBOARD_MODE or os.name != "nt":
        return
    try:
        hwnd = ctypes.windll.user32.GetForegroundWindow()
        length = ctypes.windll.user32.GetWindowTextLengthW(hwnd)
        buf = ctypes.create_unicode_buffer(length + 1)
        ctypes.windll.user32.GetWindowTextW(hwnd, buf, length + 1)
        if WINDOW_TITLE in buf.value:
            pyautogui.hotkey("alt", "tab")
    except Exception:
        pass


class OneEuroFilter:
    """Adaptive low-pass filter that tracks both smoothed position and smoothed velocity."""
    def __init__(self, min_cutoff=0.17, beta=0.062, d_cutoff=1.5):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None

    def _alpha(self, cutoff, dt):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self):
        self.x_prev = None
        self.dx_prev = 0.0
        self.t_prev = None

    def filter(self, x, t):
        if self.t_prev is None:
            self.x_prev = x
            self.t_prev = t
            return x, 0.0

        dt = max(t - self.t_prev, 1e-4)
        self.t_prev = t

        dx = (x - self.x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self.dx_prev
        self.dx_prev = dx_hat

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self.x_prev
        self.x_prev = x_hat
        return x_hat, dx_hat


# Initialize external USB webcam at 640x480
cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
cap.set(cv2.CAP_PROP_FPS, 60)

cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WINDOW_TITLE, 640, 480)

# Load the model file as bytes
model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'hand_landmarker.task')
with open(model_path, 'rb') as f:
    model_bytes = f.read()

base_options = python.BaseOptions(model_asset_buffer=model_bytes)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2,
    min_hand_detection_confidence=0.50,
    min_hand_presence_confidence=0.48,
    min_tracking_confidence=0.48
)
detector = vision.HandLandmarker.create_from_options(options)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),                 # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),                 # Index
    (5, 9), (9, 10), (10, 11), (11, 12),            # Middle
    (9, 13), (13, 14), (14, 15), (15, 16),          # Ring
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20) # Pinky & Palm
]

# State Variables
filter_x = OneEuroFilter(min_cutoff=ONE_EURO_MIN_CUTOFF, beta=ONE_EURO_BETA)
filter_y = OneEuroFilter(min_cutoff=ONE_EURO_MIN_CUTOFF, beta=ONE_EURO_BETA)
scroll_filter_x = OneEuroFilter(min_cutoff=0.50, beta=0.08)
scroll_filter_y = OneEuroFilter(min_cutoff=0.50, beta=0.08)
tap_filter = OneEuroFilter(min_cutoff=9.0, beta=0.45)

init_l, init_t, init_r, init_b, _, _ = get_active_bounds()
curr_x = (init_l + init_r) / 2.0
curr_y = (init_t + init_b) / 2.0
smooth_target_x, smooth_target_y = None, None
anchor_lock_x, anchor_lock_y = curr_x, curr_y
is_locked = True
position_history = deque(maxlen=40)
aim_auto_centered = False
action_auto_centered = False

# Fist Gesture States (Action Fist = Switch Monitors | Both Fists = Keyboard Mode)
action_fist_start = None
last_monitor_hop_time = 0.0
both_fist_start = None
last_kbd_toggle_time = 0.0

# Thumb-to-Index-PIP Tap State
touch_start_time = None
last_tap_release_time = 0.0
touch_frames = 0
is_touching = False
is_dragging = False
last_right_click_time = 0
last_middle_click_time = 0

# Peace-Sign Scroll State Variables
is_scrolling = False
scroll_enter_frames = 0
scroll_exit_frames = 0
scroll_origin_x, scroll_origin_y = None, None
scroll_enter_time = 0.0
last_scroll_pulse_time = 0.0
scroll_accum_v = 0.0
scroll_accum_h = 0.0

mode_label = "IDLE"
current_aim_anchor = None
current_action_anchor = None
BOX_ASPECT_RATIO = BASE_AIM_BOX_H / BASE_AIM_BOX_W


def angle_3d(a, b, c):
    """Calculates 3D joint angle (in degrees) at vertex b formed by landmarks a-b-c."""
    ba = np.array([a.x - b.x, a.y - b.y, a.z - b.z])
    bc = np.array([c.x - b.x, c.y - b.y, c.z - b.z])
    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-6)
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def finger_straightness(landmarks, mcp, pip, dip, tip):
    """Combines PIP and DIP 3D angles to measure internal finger bend."""
    pip_angle = angle_3d(landmarks[mcp], landmarks[pip], landmarks[dip])
    dip_angle = angle_3d(landmarks[pip], landmarks[dip], landmarks[tip])
    return 0.65 * pip_angle + 0.35 * dip_angle


def is_hand_fist(landmarks):
    """Occlusion-resistant fist detector using both curl angle and fingertip-to-MCP proximity."""
    idx_ang = finger_straightness(landmarks, 5, 6, 7, 8)
    mid_ang = finger_straightness(landmarks, 9, 10, 11, 12)
    rng_ang = finger_straightness(landmarks, 13, 14, 15, 16)
    pnk_ang = finger_straightness(landmarks, 17, 18, 19, 20)
    mean_ang = (idx_ang + mid_ang + rng_ang + pnk_ang) * 0.25

    w_pt = np.array([landmarks[0].x, landmarks[0].y])
    m_mcp = np.array([landmarks[9].x, landmarks[9].y])
    palm_len = max(float(np.linalg.norm(m_mcp - w_pt)), 1e-4)

    d_idx = float(np.linalg.norm(np.array([landmarks[8].x - landmarks[5].x, landmarks[8].y - landmarks[5].y]))) / palm_len
    d_mid = float(np.linalg.norm(np.array([landmarks[12].x - landmarks[9].x, landmarks[12].y - landmarks[9].y]))) / palm_len
    d_rng = float(np.linalg.norm(np.array([landmarks[16].x - landmarks[13].x, landmarks[16].y - landmarks[13].y]))) / palm_len
    mean_tip_ratio = (d_idx + d_mid + d_rng) / 3.0

    angle_fist = (mean_ang < FIST_CURL_MAX_ANGLE and idx_ang < (FIST_CURL_MAX_ANGLE + 8.0))
    tucked_fist = (mean_tip_ratio < FIST_TIP_MCP_MAX_RATIO and idx_ang < 122.0 and mid_ang < 122.0)
    return (angle_fist or tucked_fist), mean_ang


def thumb_to_index_pip_ratio(landmarks):
    """Normalized 3D-weighted distance from Thumb Tip (4) to Index PIP (6)."""
    p5 = np.array([landmarks[5].x, landmarks[5].y, landmarks[5].z])
    p17 = np.array([landmarks[17].x, landmarks[17].y, landmarks[17].z])
    knuckle_width_3d = max(float(np.linalg.norm(p17 - p5)), 1e-4)

    p5_2d = np.array([landmarks[5].x, landmarks[5].y])
    p17_2d = np.array([landmarks[17].x, landmarks[17].y])
    knuckle_width_2d = max(float(np.linalg.norm(p17_2d - p5_2d)), 1e-4)

    thumb_3d = np.array([landmarks[4].x, landmarks[4].y, landmarks[4].z])
    pip6_3d = np.array([landmarks[6].x, landmarks[6].y, landmarks[6].z])
    dist_3d = float(np.linalg.norm(thumb_3d - pip6_3d)) / knuckle_width_3d

    thumb_2d = np.array([landmarks[4].x, landmarks[4].y])
    pip6_2d = np.array([landmarks[6].x, landmarks[6].y])
    dist_2d = float(np.linalg.norm(thumb_2d - pip6_2d)) / knuckle_width_2d

    return 0.40 * dist_2d + 0.60 * dist_3d


def compute_anchor(landmarks, w, h):
    """Computes knuckle-weighted wrist-pivot anchor coordinates."""
    knuckle_mid_x = 0.50 * landmarks[5].x + 0.50 * landmarks[9].x
    knuckle_mid_y = 0.50 * landmarks[5].y + 0.50 * landmarks[9].y
    total_w = KNUCKLE_WEIGHT + WRIST_WEIGHT + THUMB_BASE_WEIGHT
    ax = ((KNUCKLE_WEIGHT * knuckle_mid_x +
           WRIST_WEIGHT * landmarks[0].x +
           THUMB_BASE_WEIGHT * landmarks[1].x) / total_w) * w
    ay = ((KNUCKLE_WEIGHT * knuckle_mid_y +
           WRIST_WEIGHT * landmarks[0].y +
           THUMB_BASE_WEIGHT * landmarks[1].y) / total_w) * h
    return ax, ay


def draw_hand_skeleton(img, landmarks, w, h, line_color, label_text):
    """Draws hand wireframe and role tag near wrist."""
    for start_idx, end_idx in HAND_CONNECTIONS:
        x1, y1 = int(landmarks[start_idx].x * w), int(landmarks[start_idx].y * h)
        x2, y2 = int(landmarks[end_idx].x * w), int(landmarks[end_idx].y * h)
        cv2.line(img, (x1, y1), (x2, y2), line_color, 2)
    for lm in landmarks:
        cv2.circle(img, (int(lm.x * w), int(lm.y * h)), 4, (0, 255, 0), cv2.FILLED)
    wx, wy = int(landmarks[0].x * w), int(landmarks[0].y * h)
    cv2.putText(img, label_text, (max(10, wx - 35), max(20, wy - 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, line_color, 2)


def reset_active_states():
    """Cleanly resets drags, clicks, scrolls, and filters when toggling modes or swapping hands."""
    global is_dragging, is_touching, touch_start_time, touch_frames
    global is_scrolling, scroll_enter_frames, scroll_exit_frames, scroll_origin_x, scroll_origin_y
    global scroll_accum_v, scroll_accum_h
    global smooth_target_x, smooth_target_y, is_locked, anchor_lock_x, anchor_lock_y, curr_x, curr_y
    if is_dragging:
        pyautogui.mouseUp()
        is_dragging = False
    is_touching = False
    touch_start_time = None
    touch_frames = 0
    is_scrolling = False
    scroll_enter_frames = 0
    scroll_exit_frames = 0
    scroll_origin_x, scroll_origin_y = None, None
    scroll_accum_v = 0.0
    scroll_accum_h = 0.0
    smooth_target_x, smooth_target_y = None, None
    curr_x, curr_y = pyautogui.position()
    anchor_lock_x, anchor_lock_y = curr_x, curr_y
    is_locked = True
    filter_x.reset()
    filter_y.reset()
    scroll_filter_x.reset()
    scroll_filter_y.reset()
    tap_filter.reset()
    position_history.clear()


def hop_to_next_monitor():
    """Warps cursor to the equivalent relative position on the next monitor in 'switch' mode."""
    global active_monitor_idx, curr_x, curr_y, smooth_target_x, smooth_target_y
    global anchor_lock_x, anchor_lock_y, is_locked
    if len(monitors) <= 1:
        return
    old_l, old_t, old_r, old_b = monitors[active_monitor_idx]
    rel_x = np.clip((curr_x - old_l) / max(old_r - old_l, 1), 0.05, 0.95)
    rel_y = np.clip((curr_y - old_t) / max(old_b - old_t, 1), 0.05, 0.95)

    active_monitor_idx = (active_monitor_idx + 1) % len(monitors)
    new_l, new_t, new_r, new_b = monitors[active_monitor_idx]
    curr_x = new_l + rel_x * (new_r - new_l)
    curr_y = new_t + rel_y * (new_b - new_t)
    smooth_target_x, smooth_target_y = curr_x, curr_y
    anchor_lock_x, anchor_lock_y = curr_x, curr_y
    is_locked = True
    pyautogui.moveTo(curr_x, curr_y)


def swap_hand_roles():
    """Swaps which side/hand is the Aim Box vs. Action Box."""
    global aim_on_right, AIM_OFFSET_X, ACTION_OFFSET_X, AIM_OFFSET_Y, ACTION_OFFSET_Y
    global aim_auto_centered, action_auto_centered
    aim_on_right = not aim_on_right
    AIM_OFFSET_X, ACTION_OFFSET_X = ACTION_OFFSET_X, AIM_OFFSET_X
    AIM_OFFSET_Y, ACTION_OFFSET_Y = ACTION_OFFSET_Y, AIM_OFFSET_Y
    aim_auto_centered = False
    action_auto_centered = False
    reset_active_states()


def set_mouse_mode(enabled):
    """Switches between Virtual Mouse Mode and Keyboard Mode cleanly."""
    global mouse_enabled
    if mouse_enabled == enabled:
        return
    mouse_enabled = enabled
    reset_active_states()
    if not mouse_enabled:
        focus_previous_window_if_opencv_active()


def get_pre_click_position(now_ts, fallback_x, fallback_y):
    """Retrieves the cursor position from REWIND_SECONDS ago (used only in 1-hand fallback)."""
    target_ts = now_ts - REWIND_SECONDS
    best_x, best_y = fallback_x, fallback_y
    for ts, px, py in position_history:
        if ts <= target_ts:
            best_x, best_y = px, py
        else:
            break
    return best_x, best_y


while True:
    success, img = cap.read()
    if not success:
        break

    now = time.time()
    img = cv2.flip(img, 1)
    h, w, _ = img.shape

    # Process global hotkey toggles
    if toggle_requested:
        toggle_requested = False
        set_mouse_mode(not mouse_enabled)
    if swap_requested:
        swap_requested = False
        swap_hand_roles()
    if monitor_hop_requested:
        monitor_hop_requested = False
        if MULTI_MONITOR_MODE == "switch" and len(monitors) > 1:
            hop_to_next_monitor()
            last_monitor_hop_time = now

    scr_left, scr_top, scr_right, scr_bottom, AIM_BOX_W, AIM_BOX_H = get_active_bounds()
    scr_span_w = max(scr_right - scr_left - 1, 1)
    scr_span_h = max(scr_bottom - scr_top - 1, 1)

    rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_img)
    detection_result = detector.detect(mp_image)

    aim_landmarks = None
    action_landmarks = None
    two_hand_mode = False

    aim_center_x = (w / 2.0) + AIM_OFFSET_X
    act_center_x = (w / 2.0) + ACTION_OFFSET_X

    if detection_result.hand_landmarks:
        hands_with_pos = []
        for lm in detection_result.hand_landmarks:
            ax, ay = compute_anchor(lm, w, h)
            hands_with_pos.append((ax, ay, lm))
        hands_with_pos.sort(key=lambda item: item[0])

        if len(hands_with_pos) >= 2:
            two_hand_mode = True
            left_hand = hands_with_pos[0]
            right_hand = hands_with_pos[-1]
            if aim_on_right:
                action_landmarks = left_hand[2]
                aim_landmarks = right_hand[2]
            else:
                aim_landmarks = left_hand[2]
                action_landmarks = right_hand[2]
        else:
            hx, hy, hlm = hands_with_pos[0]
            dist_to_aim = abs(hx - aim_center_x)
            dist_to_act = abs(hx - act_center_x)
            if dist_to_act < dist_to_aim and (aim_auto_centered or action_auto_centered):
                action_landmarks = hlm
                aim_landmarks = None
            else:
                aim_landmarks = hlm
                action_landmarks = hlm

    # --- FIST GESTURE EVALUATION ---
    action_is_fist = False
    aim_is_fist = False
    if action_landmarks is not None:
        action_is_fist, _ = is_hand_fist(action_landmarks)
    if aim_landmarks is not None and aim_landmarks is not action_landmarks:
        aim_is_fist, _ = is_hand_fist(aim_landmarks)

    kbd_fist_progress = 0.0
    hop_fist_progress = 0.0

    if two_hand_mode and action_is_fist and aim_is_fist:
        action_fist_start = None
        if (now - last_kbd_toggle_time) > FIST_TOGGLE_COOLDOWN:
            if both_fist_start is None:
                both_fist_start = now
            held_for = now - both_fist_start
            kbd_fist_progress = min(held_for / BOTH_FIST_KBD_TIME, 1.0)
            if held_for >= BOTH_FIST_KBD_TIME:
                set_mouse_mode(not mouse_enabled)
                last_kbd_toggle_time = now
                both_fist_start = None
                kbd_fist_progress = 0.0
    elif mouse_enabled and action_is_fist and not aim_is_fist:
        both_fist_start = None
        if MULTI_MONITOR_MODE == "switch" and len(monitors) > 1 and (now - last_monitor_hop_time) > ACTION_FIST_HOP_COOLDOWN:
            if action_fist_start is None:
                action_fist_start = now
            held_for = now - action_fist_start
            hop_fist_progress = min(held_for / ACTION_FIST_HOP_TIME, 1.0)
            if held_for >= ACTION_FIST_HOP_TIME:
                hop_to_next_monitor()
                last_monitor_hop_time = now
                action_fist_start = None
                hop_fist_progress = 0.0
    else:
        both_fist_start = None
        action_fist_start = None

    # Auto-center boxes on first detection of each hand
    if mouse_enabled and aim_landmarks is not None and AUTO_CENTER_ON_START and not aim_auto_centered:
        ax, ay = compute_anchor(aim_landmarks, w, h)
        if two_hand_mode or ((aim_on_right and ax >= w * 0.45) or (not aim_on_right and ax <= w * 0.55)):
            AIM_OFFSET_X = int(np.clip(ax - (w / 2), -w * 0.40, w * 0.40))
            AIM_OFFSET_Y = int(np.clip(ay - (h / 2), -h * 0.38, h * 0.38))
            aim_auto_centered = True

    if mouse_enabled and two_hand_mode and action_landmarks is not None and AUTO_CENTER_ON_START and not action_auto_centered:
        act_x, act_y = compute_anchor(action_landmarks, w, h)
        ACTION_OFFSET_X = int(np.clip(act_x - (w / 2), -w * 0.40, w * 0.40))
        ACTION_OFFSET_Y = int(np.clip(act_y - (h / 2), -h * 0.38, h * 0.38))
        action_auto_centered = True

    # Compute screen coordinates for both boxes
    aim_x1 = int((w - AIM_BOX_W) / 2 + AIM_OFFSET_X)
    aim_y1 = int((h - AIM_BOX_H) / 2 + AIM_OFFSET_Y)
    aim_x2 = aim_x1 + AIM_BOX_W
    aim_y2 = aim_y1 + AIM_BOX_H

    act_x1 = int((w - ACTION_BOX_W) / 2 + ACTION_OFFSET_X)
    act_y1 = int((h - ACTION_BOX_H) / 2 + ACTION_OFFSET_Y)
    act_x2 = act_x1 + ACTION_BOX_W
    act_y2 = act_y1 + ACTION_BOX_H

    aim_box_col = (255, 0, 255) if mouse_enabled else (90, 90, 90)
    act_box_col = (255, 220, 0) if mouse_enabled else (90, 90, 90)
    aim_side_tag = "R" if aim_on_right else "L"
    act_side_tag = "L" if aim_on_right else "R"
    mon_tag = "SPAN" if MULTI_MONITOR_MODE == "span" else f"M{active_monitor_idx + 1}/{len(monitors)}"

    cv2.rectangle(img, (aim_x1, aim_y1), (aim_x2, aim_y2), aim_box_col, 2)
    cv2.putText(img, f"AIM ({aim_side_tag}) [{mon_tag}]", (aim_x1, max(18, aim_y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, aim_box_col, 2)

    cv2.rectangle(img, (act_x1, act_y1), (act_x2, act_y2), act_box_col, 2)
    cv2.putText(img, f"ACTION ({act_side_tag})", (act_x1, max(18, act_y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, act_box_col, 2)

    # --- KEYBOARD MODE ---
    if not mouse_enabled:
        if aim_landmarks is not None:
            current_aim_anchor = compute_anchor(aim_landmarks, w, h)
            draw_hand_skeleton(img, aim_landmarks, w, h, (130, 130, 130), "PAUSED")
        if action_landmarks is not None and action_landmarks is not aim_landmarks:
            current_action_anchor = compute_anchor(action_landmarks, w, h)
            draw_hand_skeleton(img, action_landmarks, w, h, (130, 130, 130), "PAUSED")

        cv2.rectangle(img, (0, 0), (w, 54), (0, 0, 170), cv2.FILLED)
        cv2.putText(img, "KEYBOARD MODE (PAUSED) - Press [F8] or Hold Both Fists to Resume",
                    (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.49, (255, 255, 255), 2)

    # --- VIRTUAL MOUSE MODE ACTIVE ---
    elif aim_landmarks is not None or action_landmarks is not None:
        holding_fist_now = (action_fist_start is not None) or (both_fist_start is not None) or action_is_fist

        if aim_landmarks is not None and action_landmarks is not None and two_hand_mode:
            draw_hand_skeleton(img, aim_landmarks, w, h, (255, 120, 255), f"AIM ({aim_side_tag})")
            draw_hand_skeleton(img, action_landmarks, w, h, (255, 220, 0), f"ACTION ({act_side_tag})")
        elif aim_landmarks is not None:
            draw_hand_skeleton(img, aim_landmarks, w, h, (255, 255, 255), "1-HAND FALLBACK")
        elif action_landmarks is not None:
            draw_hand_skeleton(img, action_landmarks, w, h, (255, 220, 0), f"ACTION ({act_side_tag})")

        tap_gap = 1.50
        index_angle = 100.0
        middle_angle = 100.0

        if action_landmarks is not None:
            act_ax, act_ay = compute_anchor(action_landmarks, w, h)
            current_action_anchor = (act_ax, act_ay)
            cv2.circle(img, (int(act_ax), int(act_ay)), 7, (255, 220, 0), cv2.FILLED)

            index_angle = finger_straightness(action_landmarks, 5, 6, 7, 8)
            middle_angle = finger_straightness(action_landmarks, 9, 10, 11, 12)
            ring_angle = finger_straightness(action_landmarks, 13, 14, 15, 16)
            pinky_angle = finger_straightness(action_landmarks, 17, 18, 19, 20)

            raw_tap_gap = thumb_to_index_pip_ratio(action_landmarks)
            tap_gap, _ = tap_filter.filter(raw_tap_gap, now)
            release_threshold = THUMB_INDEX_PIP_DIST + THUMB_RELEASE_MARGIN

            thumb_x, thumb_y = action_landmarks[4].x * w, action_landmarks[4].y * h
            index_pip_x, index_pip_y = action_landmarks[6].x * w, action_landmarks[6].y * h
            index_x, index_y = action_landmarks[8].x * w, action_landmarks[8].y * h
            middle_x, middle_y = action_landmarks[12].x * w, action_landmarks[12].y * h
            ring_pip_x, ring_pip_y = action_landmarks[14].x * w, action_landmarks[14].y * h

            tap_col = (0, 0, 255) if (not is_scrolling and not holding_fist_now and tap_gap < THUMB_INDEX_PIP_DIST) else (255, 255, 0)
            cv2.circle(img, (int(index_pip_x), int(index_pip_y)), 7, (255, 0, 255), cv2.FILLED)
            cv2.line(img, (int(thumb_x), int(thumb_y)), (int(index_pip_x), int(index_pip_y)), tap_col, 2)

            filt_scroll_x, _ = scroll_filter_x.filter(act_ax, now)
            filt_scroll_y, _ = scroll_filter_y.filter(act_ay, now)

            all_fingers_open = (index_angle > 152.0 and middle_angle > 152.0 and
                                ring_angle > 150.0 and pinky_angle > 145.0)
            scroll_pose_active = (
                not holding_fist_now and
                not is_dragging and
                not all_fingers_open and
                index_angle > SCROLL_ENTER_ANGLE and
                middle_angle > SCROLL_ENTER_ANGLE and
                pinky_angle < SCROLL_PINKY_MAX_ANGLE
            )

            if not is_scrolling:
                if scroll_pose_active:
                    scroll_enter_frames += 1
                    if scroll_enter_frames >= SCROLL_ENTER_FRAMES:
                        is_scrolling = True
                        scroll_enter_frames = 0
                        scroll_exit_frames = 0
                        scroll_enter_time = now
                        scroll_origin_x, scroll_origin_y = filt_scroll_x, filt_scroll_y
                        scroll_accum_v = 0.0
                        scroll_accum_h = 0.0
                        is_touching = False
                        touch_start_time = None
                        touch_frames = 0
                else:
                    scroll_enter_frames = 0
            else:
                wants_exit = (holding_fist_now or all_fingers_open or
                              middle_angle < SCROLL_EXIT_ANGLE or index_angle < SCROLL_EXIT_ANGLE)
                if wants_exit:
                    scroll_exit_frames += 1
                    if scroll_exit_frames >= 2:
                        is_scrolling = False
                        scroll_exit_frames = 0
                        scroll_origin_x, scroll_origin_y = None, None
                        scroll_accum_v = 0.0
                        scroll_accum_h = 0.0
                        smooth_target_x, smooth_target_y = curr_x, curr_y
                        anchor_lock_x, anchor_lock_y = curr_x, curr_y
                        is_locked = True
                        last_tap_release_time = now
                        touch_frames = 0
                else:
                    scroll_exit_frames = 0
        else:
            current_action_anchor = None
            is_scrolling = False
            scroll_enter_frames = 0
            scroll_exit_frames = 0
            scroll_origin_x, scroll_origin_y = None, None
            scroll_accum_v = 0.0
            scroll_accum_h = 0.0

        # --- CURSOR MOVEMENT (Frozen in place during Peace-Sign Scroll so Aim Hand stays still) ---
        if aim_landmarks is not None:
            raw_anchor_x, raw_anchor_y = compute_anchor(aim_landmarks, w, h)
            current_aim_anchor = (raw_anchor_x, raw_anchor_y)
            filt_anchor_x, vel_x = filter_x.filter(raw_anchor_x, now)
            filt_anchor_y, vel_y = filter_y.filter(raw_anchor_y, now)

            if holding_fist_now or is_scrolling:
                smooth_target_x, smooth_target_y = curr_x, curr_y
                anchor_lock_x, anchor_lock_y = curr_x, curr_y
                is_locked = True
                cv2.circle(img, (int(filt_anchor_x), int(filt_anchor_y)), 11, (0, 220, 255), cv2.FILLED)
            else:
                tap_braking = (not two_hand_mode) and (not is_dragging) and (tap_gap < PRE_TAP_BRAKE_RATIO)
                cv2.circle(img, (int(filt_anchor_x), int(filt_anchor_y)), 8,
                           (0, 255, 180) if tap_braking else (255, 0, 255), cv2.FILLED)

                lead_anchor_x = filt_anchor_x + vel_x * VELOCITY_LEAD_SEC
                lead_anchor_y = filt_anchor_y + vel_y * VELOCITY_LEAD_SEC

                cx = ((lead_anchor_x - aim_x1) / AIM_BOX_W - 0.5) * 2.0
                cy = ((lead_anchor_y - aim_y1) / AIM_BOX_H - 0.5) * 2.0
                if INVERT_Y:
                    cy = -cy

                if cy > 0:
                    cy *= DOWNWARD_REACH_MULT

                cx = np.sign(cx) * (abs(cx) ** PRECISION_POWER_X)
                cy = np.sign(cy) * (abs(cy) ** PRECISION_POWER_Y)

                diag_boost_x = 1.0 + (CORNER_BOOST_X - 1.0) * (cy ** 2)
                diag_boost_y = 1.0 + (CORNER_BOOST_Y - 1.0) * (cx ** 2)

                final_x = np.clip(cx * diag_boost_x * EDGE_OVERSHOOT, -1.0, 1.0)
                final_y = np.clip(cy * diag_boost_y * EDGE_OVERSHOOT, -1.0, 1.0)

                raw_target_x = scr_left + ((final_x + 1.0) / 2.0) * scr_span_w
                raw_target_y = scr_top + ((final_y + 1.0) / 2.0) * scr_span_h

                if smooth_target_x is None:
                    smooth_target_x, smooth_target_y = raw_target_x, raw_target_y
                else:
                    step_dist = np.hypot(raw_target_x - smooth_target_x, raw_target_y - smooth_target_y)
                    speed_blend = min(step_dist / 80.0, 1.0)
                    target_alpha = MIN_TARGET_ALPHA + speed_blend * (MAX_TARGET_ALPHA - MIN_TARGET_ALPHA)
                    if tap_braking:
                        target_alpha *= 0.35
                    smooth_target_x += target_alpha * (raw_target_x - smooth_target_x)
                    smooth_target_y += target_alpha * (raw_target_y - smooth_target_y)

                eff_lock_radius = LOCK_RADIUS * (1.3 if tap_braking else 1.0)
                eff_breakout_radius = BREAKOUT_RADIUS * (1.4 if tap_braking else 1.0)

                dist_from_lock = np.hypot(smooth_target_x - anchor_lock_x, smooth_target_y - anchor_lock_y)
                if is_locked:
                    if dist_from_lock > eff_breakout_radius:
                        is_locked = False
                else:
                    if dist_from_lock < eff_lock_radius:
                        is_locked = True
                        anchor_lock_x, anchor_lock_y = curr_x, curr_y

                if not is_locked:
                    t_norm = min(dist_from_lock / GLIDE_RAMP_DIST, 1.0)
                    ease = t_norm * t_norm
                    glide_alpha = SLOW_GLIDE_ALPHA + ease * (FAST_GLIDE_ALPHA - SLOW_GLIDE_ALPHA)
                    if tap_braking:
                        glide_alpha *= TAP_BRAKE_FACTOR
                    curr_x += glide_alpha * (smooth_target_x - curr_x)
                    curr_y += glide_alpha * (smooth_target_y - curr_y)
                    anchor_lock_x, anchor_lock_y = curr_x, curr_y
                    pyautogui.moveTo(curr_x, curr_y)

                if not tap_braking and not is_touching:
                    position_history.append((now, curr_x, curr_y))
        else:
            current_aim_anchor = None
            filter_x.reset()
            filter_y.reset()

        # --- EXECUTE ACTION HAND OUTPUTS ---
        over_cam_window = is_cursor_over_camera_window(curr_x, curr_y)

        if both_fist_start is not None:
            mode_label = f"BOTH FISTS -> KEYBOARD MODE ({int(kbd_fist_progress * 100)}%)"

        elif holding_fist_now:
            is_touching = False
            touch_start_time = None
            touch_frames = 0
            if len(monitors) > 1 and MULTI_MONITOR_MODE == "switch":
                mode_label = f"ACTION FIST -> SWITCH MONITOR ({int(hop_fist_progress * 100)}%)"
            else:
                mode_label = "ACTION FIST (CURSOR PAUSED)"

        elif action_landmarks is not None and is_scrolling:
            if is_dragging:
                pyautogui.mouseUp()
                is_dragging = False
            is_touching = False
            touch_start_time = None
            touch_frames = 0

            if (now - scroll_enter_time) <= 0.06:
                scroll_origin_x, scroll_origin_y = filt_scroll_x, filt_scroll_y

            ox, oy = int(scroll_origin_x), int(scroll_origin_y)
            sx, sy = int(filt_scroll_x), int(filt_scroll_y)
            cv2.circle(img, (ox, oy), int(SCROLL_DEADZONE_PX), (255, 255, 0), 2)
            cv2.line(img, (ox, oy), (sx, sy), (255, 255, 0), 2)
            cv2.circle(img, (int(index_x), int(index_y)), 8, (255, 255, 0), cv2.FILLED)
            cv2.circle(img, (int(middle_x), int(middle_y)), 8, (255, 255, 0), cv2.FILLED)

            middle_pinch_dist = np.hypot(thumb_x - ring_pip_x, thumb_y - ring_pip_y)
            if ENABLE_SCROLL_MIDDLE_CLICK and middle_pinch_dist < MIDDLE_PINCH_DIST:
                mode_label = "MIDDLE CLICK"
                cv2.circle(img, (int(thumb_x), int(thumb_y)), 14, (0, 255, 255), cv2.FILLED)
                if now - last_middle_click_time > 0.5 and not over_cam_window:
                    pyautogui.middleClick()
                    last_middle_click_time = now

            elif (now - scroll_enter_time) > 0.06:
                offset_x = filt_scroll_x - scroll_origin_x
                offset_y = filt_scroll_y - scroll_origin_y

                v_dir = 1 if INVERT_SCROLL else -1
                h_dir = -1 if INVERT_SCROLL else 1

                if abs(offset_y) > SCROLL_DEADZONE_PX:
                    excess_y = abs(offset_y) - SCROLL_DEADZONE_PX
                    scroll_dir = math.copysign(1, offset_y * v_dir)
                    mode_label = "PEACE SCROLL UP" if scroll_dir > 0 else "PEACE SCROLL DOWN"

                    if (now - last_scroll_pulse_time) >= SCROLL_PULSE_INTERVAL:
                        notches = scroll_dir * (SCROLL_BASE_NOTCHES + (excess_y ** 1.25) * SCROLL_SPEED_MULT)
                        scroll_accum_v += notches * WHEEL_DELTA
                        emit_v = int(scroll_accum_v / WHEEL_DELTA) * WHEEL_DELTA
                        if emit_v != 0:
                            send_native_scroll(vertical_units=emit_v)
                            scroll_accum_v -= emit_v
                        last_scroll_pulse_time = now

                elif HSCROLL_ENABLED and abs(offset_x) > SCROLL_DEADZONE_PX * 1.3:
                    excess_x = abs(offset_x) - (SCROLL_DEADZONE_PX * 1.3)
                    h_scroll_dir = math.copysign(1, offset_x * h_dir)
                    mode_label = "PEACE H-SCROLL RIGHT" if h_scroll_dir > 0 else "PEACE H-SCROLL LEFT"

                    if (now - last_scroll_pulse_time) >= SCROLL_PULSE_INTERVAL:
                        h_notches = h_scroll_dir * (SCROLL_BASE_NOTCHES + (excess_x ** 1.25) * SCROLL_SPEED_MULT)
                        scroll_accum_h += h_notches * WHEEL_DELTA
                        emit_h = int(scroll_accum_h / WHEEL_DELTA) * WHEEL_DELTA
                        if emit_h != 0:
                            send_native_scroll(horizontal_units=emit_h)
                            scroll_accum_h -= emit_h
                        last_scroll_pulse_time = now
                else:
                    scroll_accum_v = 0.0
                    scroll_accum_h = 0.0
                    mode_label = "PEACE SCROLL READY (Move Action Hand Up/Down)"

        elif action_landmarks is not None:
            mode_tag = "2-BOX" if two_hand_mode else ("ACTION-ONLY" if aim_landmarks is None else "1-HAND")
            state_tag = "LOCK" if is_locked else "MOVE"
            cam_guard_tag = " [CAM-SAFE]" if over_cam_window else ""
            mode_label = f"{mode_tag} {state_tag} [{mon_tag}]{cam_guard_tag}"

            # LEFT CLICK & DRAG (Thumb Tip 4 tapping Index PIP 6 in Action Box)
            thumb_tapped = (tap_gap < THUMB_INDEX_PIP_DIST) and (index_angle > RELAXED_INDEX_MIN_ANGLE)
            thumb_released = (tap_gap > release_threshold)

            if not is_touching:
                if thumb_tapped and (now - last_tap_release_time) > TAP_COOLDOWN:
                    touch_frames += 1
                    if touch_frames >= TAP_CONFIRM_FRAMES:
                        is_touching = True
                        touch_start_time = now
                        touch_frames = 0
                        if not two_hand_mode and aim_landmarks is not None:
                            curr_x, curr_y = get_pre_click_position(now, curr_x, curr_y)
                            smooth_target_x, smooth_target_y = curr_x, curr_y
                            anchor_lock_x, anchor_lock_y = curr_x, curr_y
                            is_locked = True
                            pyautogui.moveTo(curr_x, curr_y)
                else:
                    touch_frames = 0
            else:
                touch_elapsed = now - touch_start_time
                if thumb_released or (is_dragging and touch_elapsed > MAX_DRAG_DURATION):
                    if is_dragging:
                        pyautogui.mouseUp()
                        is_dragging = False
                    elif not over_cam_window:
                        pyautogui.click()
                    is_touching = False
                    touch_start_time = None
                    last_tap_release_time = now
                    if not two_hand_mode and aim_landmarks is not None:
                        anchor_lock_x, anchor_lock_y = curr_x, curr_y
                        is_locked = True

            if is_touching:
                cv2.circle(img, (int(index_pip_x), int(index_pip_y)), 14, (0, 0, 255), cv2.FILLED)
                if not is_dragging and touch_start_time is not None and (now - touch_start_time) >= DRAG_HOLD_TIME:
                    if not over_cam_window:
                        pyautogui.mouseDown()
                        is_dragging = True
                if over_cam_window:
                    mode_label = "CAM WINDOW PROTECTED (Click Blocked)"
                else:
                    mode_label = "DRAGGING" if is_dragging else "CLICK"

            # RIGHT CLICK (Curling middle finger tighter than index in Action Box)
            if (not is_touching and not is_dragging and
                    index_angle > RELAXED_INDEX_MIN_ANGLE and
                    middle_angle < (index_angle - RIGHT_CLICK_CURL_DIFF)):
                mode_label = "CAM WINDOW PROTECTED" if over_cam_window else "RIGHT CLICK"
                cv2.circle(img, (int(middle_x), int(middle_y)), 14, (255, 0, 0), cv2.FILLED)
                if now - last_right_click_time > 0.5 and not over_cam_window:
                    if not two_hand_mode and aim_landmarks is not None:
                        curr_x, curr_y = get_pre_click_position(now, curr_x, curr_y)
                        smooth_target_x, smooth_target_y = curr_x, curr_y
                        pyautogui.moveTo(curr_x, curr_y)
                    pyautogui.rightClick()
                    last_right_click_time = now

        cv2.putText(img, f"{mode_label} | [F8] Kbd [S/F9] Swap [M/F10] Mon [Q] Quit", (12, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 255, 255), 2)

    else:
        reset_active_states()
        current_aim_anchor = None
        current_action_anchor = None
        cv2.putText(img, "NO HANDS | [F8] Kbd [S/F9] Swap [M/F10] Mon [Q] Quit", (12, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 255, 255), 2)

    # Progress bars at bottom: Cyan = Action Fist Monitor Hop | Orange = Both Fists Keyboard Mode
    if hop_fist_progress > 0.0:
        bar_w = int(w * hop_fist_progress)
        cv2.rectangle(img, (0, h - 10), (bar_w, h), (255, 220, 0), cv2.FILLED)
    elif kbd_fist_progress > 0.0:
        bar_w = int(w * kbd_fist_progress)
        cv2.rectangle(img, (0, h - 10), (bar_w, h), (0, 165, 255), cv2.FILLED)

    cv2.imshow(WINDOW_TITLE, img)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('s'):
        swap_hand_roles()
    elif key == ord('m'):
        MULTI_MONITOR_MODE = "span" if MULTI_MONITOR_MODE == "switch" else "switch"
        reset_active_states()
    elif key == ord('c'):
        if current_aim_anchor is not None:
            AIM_OFFSET_X = int(current_aim_anchor[0] - (w / 2))
            AIM_OFFSET_Y = int(current_aim_anchor[1] - (h / 2))
            aim_auto_centered = True
        if current_action_anchor is not None:
            ACTION_OFFSET_X = int(current_action_anchor[0] - (w / 2))
            ACTION_OFFSET_Y = int(current_action_anchor[1] - (h / 2))
            action_auto_centered = True
    elif key == ord('r'):
        reset_active_states()
    elif key == ord('-'):
        THUMB_INDEX_PIP_DIST = round(max(0.15, THUMB_INDEX_PIP_DIST - 0.02), 2)
    elif key == ord('='):
        THUMB_INDEX_PIP_DIST = round(min(1.20, THUMB_INDEX_PIP_DIST + 0.02), 2)
    elif key == ord('['):
        BASE_AIM_BOX_W = max(70, BASE_AIM_BOX_W - 10)
        BASE_AIM_BOX_H = max(45, int(BASE_AIM_BOX_W * BOX_ASPECT_RATIO))
    elif key == ord(']'):
        BASE_AIM_BOX_W = min(320, BASE_AIM_BOX_W + 10)
        BASE_AIM_BOX_H = max(45, int(BASE_AIM_BOX_W * BOX_ASPECT_RATIO))

if is_dragging:
    pyautogui.mouseUp()
hotkey_listener.stop()
detector.close()
cap.release()
cv2.destroyAllWindows()
