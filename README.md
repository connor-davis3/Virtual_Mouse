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

## Architecture & Design Decisions

```text
Webcam Frame (640x480 @ 60fps)
       │
       ▼
MediaPipe HandLandmarker (2 Hands, 21 3D Landmarks/Hand)
       │
       ├──► Left/Right Spatial Sorting ──► Aim Hand vs. Action Hand
       │
       ├──► Aim Pipeline:
       │      Knuckle-Weighted Anchor ─► 1€ Filter + Velocity Lead ─► Power Curve ─► Hysteresis Lock ─► Cursor Move
       │
       └──► Action Pipeline:
              3D Joint Angles & Normalized Ratios ─► State Machine (Click / Drag / Right-Click / Peace Scroll / Fist Hop)
                                                           │
                                                           ▼
                                              Win32 SendInput / PyAutoGUI
