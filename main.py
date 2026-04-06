"""
Neon Hand Tracking Effect
Requirements: pip install mediapipe opencv-python numpy
Run: python neon_hands.py
"""

import cv2
import mediapipe as mp
import numpy as np
import math
import random
import time

# ── MediaPipe setup ──────────────────────────────────────────────────────────
mp_hands = mp.solutions.hands
hands_detector = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6,
)

# ── Fingertip & palm landmark indices ───────────────────────────────────────
FINGERTIPS   = [4, 8, 12, 16, 20]   # thumb → pinky
PALM_CENTER  = 0                     # wrist as anchor
ADJACENT_PAIRS = [(4,8),(8,12),(12,16),(16,20)]  # fingertip threads

# ── Particle system ──────────────────────────────────────────────────────────
class Particle:
    __slots__ = ("x","y","vx","vy","life","max_life","color","size")
    def __init__(self, x, y, color):
        angle  = random.uniform(0, 2*math.pi)
        speed  = random.uniform(0.5, 2.5)
        self.x, self.y     = float(x), float(y)
        self.vx, self.vy   = math.cos(angle)*speed, math.sin(angle)*speed
        self.life = self.max_life = random.randint(15, 40)
        self.color = color
        self.size  = random.randint(1, 3)

    def update(self):
        self.x  += self.vx
        self.y  += self.vy
        self.vy += 0.05          # gentle gravity
        self.vx *= 0.97
        self.life -= 1
        return self.life > 0

    def draw(self, canvas):
        alpha = self.life / self.max_life
        r = int(self.color[0]*alpha)
        g = int(self.color[1]*alpha)
        b = int(self.color[2]*alpha)
        px, py = int(self.x), int(self.y)
        if 0 <= px < canvas.shape[1] and 0 <= py < canvas.shape[0]:
            cv2.circle(canvas, (px, py), self.size, (b,g,r), -1)


# ── Glow helper ──────────────────────────────────────────────────────────────
def draw_glowing_line(canvas, p1, p2, color, base_thickness=2, glow_layers=6):
    """Draw a line with additive glow by layering blurred copies."""
    x1,y1 = int(p1[0]), int(p1[1])
    x2,y2 = int(p2[0]), int(p2[1])
    b,g,r  = color[2], color[1], color[0]
    for i in range(glow_layers, 0, -1):
        alpha     = (i / glow_layers) ** 1.8
        thickness = base_thickness + (glow_layers - i) * 3
        col = (int(b*alpha), int(g*alpha), int(r*alpha))
        cv2.line(canvas, (x1,y1), (x2,y2), col, thickness, cv2.LINE_AA)

def draw_glowing_circle(canvas, center, radius, color, glow_layers=5):
    cx, cy = int(center[0]), int(center[1])
    b,g,r  = color[2], color[1], color[0]
    for i in range(glow_layers, 0, -1):
        alpha = (i / glow_layers) ** 1.5
        thick = 1 + (glow_layers - i)
        col   = (int(b*alpha), int(g*alpha), int(r*alpha))
        cv2.circle(canvas, (cx,cy), radius + (glow_layers-i)*2, col, thick, cv2.LINE_AA)


# ── Color cycling ────────────────────────────────────────────────────────────
def neon_cycle(t, shift=0.0):
    """Return an RGB neon colour that cycles slowly over time."""
    period = 6.0   # seconds per full cycle
    phase  = (t / period + shift) % 1.0
    # Cycle: cyan → magenta → blue → cyan
    if phase < 0.33:
        s = phase / 0.33
        r = int(255 * s)
        g = int(255 * (1-s))
        b = 255
    elif phase < 0.66:
        s = (phase-0.33) / 0.33
        r = 255
        g = 0
        b = int(255 * (1-s))
    else:
        s = (phase-0.66) / 0.34
        r = int(255 * (1-s))
        g = int(255 * s)
        b = 255
    return (r, g, b)


# ── Velocity tracker ─────────────────────────────────────────────────────────
class VelocityTracker:
    def __init__(self, smooth=5):
        self.prev   = {}
        self.speeds = {}
        self.smooth = smooth
        self._hist  = {}

    def update(self, idx, pos):
        if idx in self.prev:
            dx = pos[0] - self.prev[idx][0]
            dy = pos[1] - self.prev[idx][1]
            spd = math.hypot(dx, dy)
        else:
            spd = 0.0
        self.prev[idx] = pos
        hist = self._hist.setdefault(idx, [])
        hist.append(spd)
        if len(hist) > self.smooth:
            hist.pop(0)
        self.speeds[idx] = sum(hist) / len(hist)

    def get(self, idx):
        return self.speeds.get(idx, 0.0)


# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)
    cap.set(cv2.CAP_PROP_FPS, 60)

    particles: list[Particle] = []
    vel_tracker = VelocityTracker()
    start_time  = time.time()

    print("Neon Hand Tracker — press Q to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]
        t     = time.time() - start_time

        # Pure black canvas
        canvas = np.zeros((h, w, 3), dtype=np.uint8)

        # ── Hand detection ─────────────────────────────────────────────────
        rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands_detector.process(rgb)

        if results.multi_hand_landmarks:
            for hand_idx, lm_list in enumerate(results.multi_hand_landmarks):
                lms = lm_list.landmark
                pts = {i: (lms[i].x * w, lms[i].y * h) for i in range(21)}

                palm = pts[PALM_CENTER]

                # Per-fingertip colour shift so each finger has a different hue offset
                for fi, tip_idx in enumerate(FINGERTIPS):
                    tip   = pts[tip_idx]
                    shift = fi * 0.2 + hand_idx * 0.5
                    color = neon_cycle(t, shift)

                    # Velocity → glow brightness multiplier
                    vel_tracker.update((hand_idx, tip_idx), tip)
                    speed    = vel_tracker.get((hand_idx, tip_idx))
                    bright   = min(1.0, 0.4 + speed / 20.0)
                    glow_col = tuple(int(c * bright) for c in color)
                    layers   = int(6 + speed / 5)  # more layers = bigger glow

                    # String from fingertip to palm
                    draw_glowing_line(canvas, tip, palm, glow_col,
                                      base_thickness=2, glow_layers=layers)

                    # Fingertip dot
                    draw_glowing_circle(canvas, tip, 4, glow_col, glow_layers=layers)

                    # Spawn particles at fingertip
                    spawn_count = max(1, int(speed / 4))
                    for _ in range(spawn_count):
                        particles.append(Particle(tip[0], tip[1], color))

                # Thin threads between adjacent fingertips
                thread_color = neon_cycle(t, hand_idx * 0.5 + 0.1)
                for a_idx, b_idx in ADJACENT_PAIRS:
                    draw_glowing_line(canvas, pts[a_idx], pts[b_idx],
                                      thread_color, base_thickness=1, glow_layers=3)

        # ── Particles ──────────────────────────────────────────────────────
        particles = [p for p in particles if p.update()]
        for p in particles:
            p.draw(canvas)
        # Limit particle count
        if len(particles) > 1200:
            particles = particles[-1200:]

        # ── Post-process glow bloom (blur + blend) ─────────────────────────
        blur   = cv2.GaussianBlur(canvas, (21, 21), 0)
        canvas = cv2.addWeighted(canvas, 1.0, blur, 0.55, 0)

        cv2.imshow("✦ Neon Hand Tracker", canvas)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    hands_detector.close()


if __name__ == "__main__":
    main()
