"""
gesture_engine.py
Watches your hand via MediaPipe and returns gesture commands.
"""
import math
import collections

try:
    import mediapipe as mp
    MP_OK    = True
    mp_hands = mp.solutions.hands
    mp_draw  = mp.solutions.drawing_utils
    mp_style = mp.solutions.drawing_styles
except ImportError:
    MP_OK = False
    print("MediaPipe not found. Run: pip install mediapipe")

# Every possible gesture and how to display it
# Format: "command key" -> ("display label", (Blue, Green, Red color))
GESTURES = {
    "JOINT_UP":   ("JOINT UP",     (50,  230,  50)),
    "JOINT_DOWN": ("JOINT DOWN",   (50,  150, 255)),
    "ROT_LEFT":   ("ROTATE LEFT",  (255, 200,   0)),
    "ROT_RIGHT":  ("ROTATE RIGHT", (0,   200, 255)),
    "ESTOP":      ("E-STOP",       (0,    40, 255)),
    "GRIP_OPEN":  ("GRIP OPEN",    (50,  255, 180)),
    "GRIP_CLOSE": ("GRIP CLOSE",   (200,  80, 255)),
    "SPEED_UP":   ("SPEED UP",     (0,   140, 255)),
    "HOME":       ("HOME",         (100, 255, 100)),
    "SAVE_WP":    ("SAVE WAYPOINT",(0,   200, 180)),
    "IDLE":       ("IDLE",         (80,   80,  80)),
}


class GestureRecognizer:
    """
    Looks at the 21 hand landmarks from MediaPipe and
    figures out which gesture you are making.
    """

    def __init__(self):
        # Buffer stores last 5 guesses to smooth out jitter
        self.buf  = collections.deque(maxlen=5)
        self.last = "IDLE"

    def _fingers_up(self, lm):
        """
        Returns a list of 5 True/False values.
        True means that finger is extended (pointing up).
        Order: [thumb, index, middle, ring, pinky]
        """
        up = []
        # Thumb: compare x position of tip vs knuckle
        up.append(lm[4].x < lm[3].x)
        # Other fingers: tip is higher on screen than middle knuckle
        for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]:
            up.append(lm[tip].y < lm[pip].y)
        return up

    def _pinch_distance(self, lm):
        """Measures how close thumb tip and index tip are."""
        return math.hypot(lm[4].x - lm[8].x, lm[4].y - lm[8].y)

    def classify(self, hand_landmarks):
        """
        Takes MediaPipe hand landmarks.
        Returns (gesture_key, confidence_score).
        """
        lm       = hand_landmarks.landmark
        up       = self._fingers_up(lm)
        thumb, idx, mid, ring, pinky = up
        pinch    = self._pinch_distance(lm)
        go_right = lm[5].x > lm[0].x  # is hand pointing right?

        key  = "IDLE"
        conf = 0.70

        if not any(up):
            # All fingers closed = fist = emergency stop
            key, conf = "ESTOP", 0.96

        elif all(up):
            # All fingers open = open palm = open gripper
            key, conf = "GRIP_OPEN", 0.93

        elif thumb and not idx and not mid and not ring and not pinky:
            # Only thumb up = thumbs up = save waypoint
            key, conf = "SAVE_WP", 0.90

        elif thumb and not idx and not mid and not ring and pinky:
            # Thumb and pinky = call me sign = go home
            key, conf = "HOME", 0.88

        elif not thumb and idx and mid and not ring and not pinky:
            # Index and middle = peace sign = speed up
            key, conf = "SPEED_UP", 0.86

        elif pinch < 0.055:
            # Thumb and index very close = pinch = close gripper
            key, conf = "GRIP_CLOSE", 0.87

        elif not thumb and idx and not mid and not ring and not pinky:
            # Only index finger up
            if lm[8].y < lm[0].y - 0.10:
                key, conf = "JOINT_UP", 0.92   # pointing up
            else:
                key, conf = "JOINT_DOWN", 0.90  # pointing down

        elif idx and not mid and not ring and not pinky:
            # Index pointing sideways
            if go_right:
                key, conf = "ROT_RIGHT", 0.83
            else:
                key, conf = "ROT_LEFT", 0.83

        # Smoothing: only change gesture if 3 of last 5 frames agree
        self.buf.append(key)
        stable = max(set(self.buf), key=self.buf.count)
        if self.buf.count(stable) >= 3:
            self.last = stable

        return self.last, conf


class DemoSimulator:
    """
    Cycles through gestures automatically.
    Use this when you have no camera available to test.
    """
    SEQ = [
        ("HOME",       2.2),
        ("JOINT_UP",   1.3),
        ("JOINT_UP",   1.1),
        ("ROT_RIGHT",  1.2),
        ("GRIP_CLOSE", 1.4),
        ("SPEED_UP",   1.0),
        ("ROT_LEFT",   1.2),
        ("GRIP_OPEN",  1.3),
        ("SAVE_WP",    1.1),
        ("ESTOP",      1.8),
        ("HOME",       2.0),
        ("IDLE",       1.0),
    ]

    def __init__(self):
        import time
        self.idx = 0
        self.t   = time.time()

    def get(self):
        import time
        key, dur = self.SEQ[self.idx]
        if time.time() - self.t >= dur:
            self.idx = (self.idx + 1) % len(self.SEQ)
            self.t   = time.time()
        return key, 0.88