"""
hud.py
Draws all on-screen information on the camera frame using OpenCV.
"""
import cv2
import datetime
import math
from gesture_engine import GESTURES
from robot_arm import JOINTS, LIMITS


class HUD:

    F  = cv2.FONT_HERSHEY_SIMPLEX
    FD = cv2.FONT_HERSHEY_DUPLEX

    def draw(self, frame, gesture, conf, robot, fps):
        h, w     = frame.shape[:2]
        lbl, col = GESTURES.get(gesture, GESTURES["IDLE"])
        self._topbar(frame, w, col, fps)
        self._gesture_box(frame, lbl, col, conf)
        self._joint_panel(frame, w, robot)
        self._robot_arm_2d(frame, w, h, robot)
        self._bottombar(frame, h, w, robot)
        if robot.estop:
            self._estop_overlay(frame, h, w)

    def _topbar(self, frame, w, col, fps):
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 54), (5, 8, 16), -1)
        cv2.addWeighted(overlay, 0.88, frame, 0.12, 0, frame)
        cv2.line(frame, (0, 54), (w, 54), col, 2)
        cv2.putText(frame, "GESTURE", (14, 32),
                    self.FD, 0.72, (0, 220, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, "BOT", (104, 32),
                    self.FD, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, "Virtual Teach Pendant", (170, 24),
                    self.F, 0.42, (80, 100, 120), 1, cv2.LINE_AA)
        cv2.putText(frame, "FPS " + str(round(fps, 1)), (w - 115, 22),
                    self.F, 0.44, (100, 200, 100), 1, cv2.LINE_AA)
        cv2.putText(frame,
                    datetime.datetime.now().strftime("%H:%M:%S"),
                    (w - 115, 40), self.F, 0.38, (80, 100, 100), 1, cv2.LINE_AA)

    def _gesture_box(self, frame, lbl, col, conf):
        cv2.rectangle(frame, (10, 62), (225, 148), (12, 16, 24), -1)
        cv2.rectangle(frame, (10, 62), (225, 148), col, 1)
        cv2.putText(frame, "ACTIVE GESTURE", (16, 78),
                    self.F, 0.35, (80, 100, 120), 1, cv2.LINE_AA)
        cv2.putText(frame, lbl, (16, 106),
                    self.FD, 0.56, col, 1, cv2.LINE_AA)
        cv2.putText(frame, "CONF", (16, 125),
                    self.F, 0.3, (80, 80, 80), 1, cv2.LINE_AA)
        cv2.rectangle(frame, (48, 117), (212, 124), (20, 20, 20), -1)
        cv2.rectangle(frame, (48, 117),
                      (48 + int(164 * conf), 124), col, -1)

    def _joint_panel(self, frame, w, robot):
        rx = w - 192
        cv2.rectangle(frame, (rx, 62), (w - 8, 200), (12, 16, 24), -1)
        cv2.rectangle(frame, (rx, 62), (w - 8, 200), (30, 40, 55), 1)
        cv2.putText(frame, "JOINT STATUS", (rx + 8, 78),
                    self.F, 0.35, (80, 100, 120), 1, cv2.LINE_AA)
        for i in range(len(JOINTS)):
            name    = JOINTS[i]
            val     = robot.joints[i]
            y       = 94 + i * 22
            lo, hi  = LIMITS[i]
            pct     = (val - lo) / (hi - lo)
            active  = (i == robot.active)
            c       = (0, 220, 255) if active else (120, 140, 160)
            prefix  = ">" if active else " "
            cv2.putText(frame, prefix + name,
                        (rx + 8, y + 8), self.F, 0.33, c, 1, cv2.LINE_AA)
            cv2.rectangle(frame, (rx + 70, y), (rx + 174, y + 8),
                          (20, 20, 20), -1)
            cv2.rectangle(frame, (rx + 70, y),
                          (rx + 70 + int(104 * pct), y + 8), c, -1)
            cv2.putText(frame, str(round(val)) + "d",
                        (rx + 177, y + 8), self.F, 0.28, c, 1, cv2.LINE_AA)

    def _robot_arm_2d(self, frame, w, h, robot):
        """Draws a 2D side view of the robot arm using basic trigonometry."""
        seg_lengths = [0, 100, 90, 65, 45]
        colors      = [
            (0,   200, 255),
            (0,   255, 157),
            (255, 180,   0),
            (255,  80, 120),
            (180,  80, 255)
        ]
        ox    = w * 2 // 3
        oy    = h * 3 // 4
        pts   = [(ox, oy)]
        angle = -90.0

        for i in range(1, 5):
            if i == 1:
                angle += robot.joints[0] * 0.4
            else:
                angle += robot.joints[i - 1]
            rad = math.radians(angle)
            nx  = int(pts[-1][0] + seg_lengths[i] * math.cos(rad))
            ny  = int(pts[-1][1] + seg_lengths[i] * math.sin(rad))
            pts.append((nx, ny))

        for i in range(1, len(pts)):
            col    = (0, 40, 200) if robot.estop else colors[i - 1]
            active = (i - 1 == robot.active)
            cv2.line(frame, pts[i-1], pts[i],
                     col, 10 if active else 8, cv2.LINE_AA)
            cv2.line(frame, pts[i-1], pts[i],
                     (255, 255, 255), 2, cv2.LINE_AA)
            jc = (0, 220, 255) if active else (200, 200, 200)
            cv2.circle(frame, pts[i-1], 8 if active else 6, jc, -1)

        # Draw gripper at the end
        ex, ey  = pts[-1]
        opening = 14 if robot.grip_open else 4
        gc      = (100, 255, 180) if robot.grip_open else (255, 100, 100)
        cv2.line(frame, (ex, ey), (ex - opening, ey + 20), gc, 4, cv2.LINE_AA)
        cv2.line(frame, (ex, ey), (ex + opening, ey + 20), gc, 4, cv2.LINE_AA)
        cv2.circle(frame, (ex, ey), 5, gc, -1)

        # Draw base platform
        cv2.rectangle(frame, (ox-28, oy), (ox+28, oy+14), (40, 50, 70), -1)
        cv2.rectangle(frame, (ox-28, oy), (ox+28, oy+14), (80,100,120), 2)

    def _bottombar(self, frame, h, w, robot):
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h-38), (w, h), (5, 8, 16), -1)
        cv2.addWeighted(overlay, 0.88, frame, 0.12, 0, frame)
        cv2.line(frame, (0, h-38), (w, h-38), (30, 40, 55), 1)

        sc = (0, 220, 255) if robot.speed > 1 else (100, 255, 100)
        cv2.putText(frame, "SPEED " + str(robot.speed) + "x",
                    (12, h-18), self.F, 0.4, sc, 1, cv2.LINE_AA)
        cv2.putText(frame, "WP:" + str(len(robot.waypoints)),
                    (135, h-18), self.F, 0.4, (180, 180, 80), 1, cv2.LINE_AA)
        gc  = (100, 255, 180) if robot.grip_open else (255, 100, 100)
        gst = "OPEN" if robot.grip_open else "CLOSED"
        cv2.putText(frame, "GRIP:" + gst,
                    (195, h-18), self.F, 0.4, gc, 1, cv2.LINE_AA)
        cv2.putText(frame,
                    "JOINT:" + JOINTS[robot.active] + "  [1-5 keys]",
                    (330, h-18), self.F, 0.36, (120, 140, 160), 1, cv2.LINE_AA)
        sc2 = (0, 50, 255) if robot.estop else (0, 180, 80)
        cv2.putText(frame, "E-STOP" if robot.estop else "RUNNING",
                    (w-100, h-18), self.F, 0.42, sc2, 1, cv2.LINE_AA)

    def _estop_overlay(self, frame, h, w):
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 60), -1)
        cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
        cv2.rectangle(frame, (0, 0), (w, h), (0, 0, 220), 4)
        text = "EMERGENCY STOP ACTIVE"
        tw   = cv2.getTextSize(text, self.FD, 0.9, 2)[0][0]
        cv2.putText(frame, text, (w//2 - tw//2, h//2),
                    self.FD, 0.9, (0, 50, 255), 2, cv2.LINE_AA)