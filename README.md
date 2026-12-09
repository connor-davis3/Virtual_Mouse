# Virtual Hand Mouse

A low-latency, two-handed computer-vision mouse controller built with **MediaPipe Hand Landmarker**, **OpenCV**, and **Win32 APIs**. Designed for real-world desktop ergonomics, it decouples cursor aiming from click/scroll actions to eliminate the "Midas touch" cursor drift common in single-hand webcam controllers.

![Demo Placeholder](docs/demo.gif)
> *Tip: Replace `docs/demo.gif` with a 15-second screen capture showing the OpenCV overlay alongside browser navigation and scrolling.*

---

## Key Features

* **Decoupled Dual-Zone Control (Aim vs. Action):** Separates spatial tracking into two customizable camera zones—one hand steers the cursor while the other handles clicks, drags, and scrolling—with automatic single-hand fallback when only one hand is visible.
* **Jitter-Free Cursor Stabilization:** Combines an adaptive **1€ (One-Euro) Filter** with velocity lead, non-linear precision curves, and a hysteresis hover-lock (`LOCK_RADIUS` / `BREAKOUT_RADIUS`) so the pointer stays rock-steady over small UI targets.
* **Cursor-Locked Peace-Sign Scrolling:** Extending the index and middle fingers on the Action Hand freezes cursor movement and converts vertical/horizontal hand displacement into hardware-identical Windows `SendInput` wheel events (`MOUSEEVENTF_WHEEL` / `MOUSEEVENTF_HWHEEL`).
* **Occlusion-Resistant 3D Gesture Recognition:** Uses 3D joint angles (`PIP` and `DIP` bend) and knuckle-normalized distances rather than raw 2D pixel thresholds, keeping thumb-to-index-PIP clicks, right-click curls, and fist holds reliable across camera angles.
* **Multi-Monitor & Keyboard Mode Support:** Supports per-monitor switching (`M1/M2` via Action-Hand fist hold or `F10`) and continuous multi-screen spanning (`SPAN`), plus instant pause/resume (`F8` or dual-fist hold) with automatic `Alt+Tab` focus return for typing.
* **Self-Click Loop Protection:** Uses Win32 `WindowFromPoint` checks to block synthetic clicks on the preview window itself, preventing modal titlebar/border freezes.

---

## Actions & Controls Reference

### 1. Hand Gestures & What Each Action Does

| Action Name | Hand / Zone | How to Perform It | What It Does |
| :--- | :--- | :--- | :--- |
| **Cursor Aiming** | **Aim Hand** (`AIM` box) | Move your hand smoothly inside the purple `AIM` box | Steers the desktop cursor using a knuckle-weighted anchor, 1€ smoothing, and a hysteresis hover-lock that snaps onto small buttons/links without jitter. |
| **Left Click** | **Action Hand** (`ACTION` box) | Tap your **Thumb Tip** against the middle joint (**PIP**) of your **Index Finger** and release (`< 0.35s`) | Triggers a standard left mouse click at the Aim Hand's locked cursor position without disturbing cursor aim. |
| **Click & Drag** | **Action Hand** (`ACTION` box) | Touch and **hold** your **Thumb Tip** against your **Index PIP** (`≥ 0.35s`), then move your **Aim Hand** | Holds the left mouse button down (`DRAGGING` on HUD) so you can highlight text, drag files, or move windows. Release your thumb to drop. |
| **Right Click** | **Action Hand** (`ACTION` box) | Keep your index finger relaxed/extended and curl your **Middle Finger** sharply inward (`> 22°` tighter than index) | Opens context menus (`RIGHT CLICK` on HUD) with a `0.5s` cooldown to prevent accidental double-triggers. |
| **Peace-Sign Scroll (Vertical & Horizontal)** | **Action Hand** (`ACTION` box) | Raise your **Index + Middle** fingers in a peace sign while keeping your **Pinky** curled, then shift your Action Hand up, down, left, or right | Freezes the cursor in place so your Aim Hand can rest, sets a neutral deadzone ring, and emits native Win32 `SendInput` scroll ticks (`PEACE SCROLL UP` / `DOWN` / `H-SCROLL`) proportional to how far you move from the ring. |
| **Switch Monitor** | **Action Hand** (`ACTION` box) | Clench **only your Action Hand** into a fist and hold for `0.35s` (while `MULTI_MONITOR_MODE = "switch"`) | Fills the cyan progress bar and warps the cursor to the matching relative position on your next monitor (`M1/M2` → `M2/M2`), preserving full Aim Box precision per screen. |
| **Toggle Keyboard Mode (Pause/Resume)** | **Both Hands** | Clench **both hands** into fists simultaneously and hold for `0.45s` | Fills the orange progress bar and toggles between active **Virtual Mouse Mode** and **Keyboard Mode (Paused)**. When pausing, it automatically `Alt+Tab`s out of the camera window so you can type immediately. |
| **1-Hand Fallback Mode** | **Single Hand** | Lower one hand out of frame so only one hand is visible | Automatically combines aiming and thumb-to-index-PIP clicking on the single visible hand, applying a pre-tap speed brake and a `120 ms` position rewind on click to prevent downward tap drift. |

---

### 2. Keyboard Shortcuts & Hotkeys

| Key / Hotkey | Scope | What It Does |
| :--- | :--- | :--- |
| **`F8`** or **`Ctrl + Alt + M`** | Global (works from any app) | Toggles **Virtual Mouse Mode** ↔ **Keyboard Mode (Paused)** and resets any active drag or scroll state. |
| **`F9`** or **`S`** | Global (`F9`) / Window (`S`) | Swaps the **Aim Hand** and **Action Hand** (`R` ↔ `L`) for left- or right-handed use. |
| **`F10`** | Global (works from any app) | Hops the cursor immediately to the next display when in `"switch"` multi-monitor mode. |
| **`M`** | OpenCV Window | Switches multi-monitor behavior between **`switch`** (one screen at a time, full precision) and **`span`** (continuous cursor across all screens). |
| **`C`** | OpenCV Window | Re-centers both the `AIM` and `ACTION` boxes directly over your hands' current positions. |
| **`[`** / **`]`** | OpenCV Window | Shrinks (`[`) or enlarges (`]`) the `AIM` box—smaller increases cursor speed/reach; larger increases fine-aim precision. |
| **`-`** / **`=`** | OpenCV Window | Tightens (`-`) or loosens (`=`) the thumb-to-index-PIP click detection threshold. |
| **`R`** | OpenCV Window | Emergency reset—releases any held mouse button, clears scroll state, and re-locks filters. |
| **`Q`** | OpenCV Window | Releases any active drag, stops background listeners, and closes the application. |

---

## Installation & Setup

### 1. System Requirements
* **Operating System:** Windows 10 or Windows 11 (recommended for native Win32 multi-monitor enumeration, `SendInput` wheel scrolling, and window-click protection; falls back to PyAutoGUI on macOS/Linux)
* **Python:** Python 3.9 – 3.12 (`64-bit`)
* **Camera:** Standard built-in or external USB webcam (`640x480` at `30–60 FPS`)

### 2. Clone the Repository
Open PowerShell, Command Prompt, or Git Bash and run:
```bash
git clone [https://github.com/](https://github.com/)<your-username>/virtual-hand-mouse.git
cd virtual-hand-mouse
