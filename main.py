"""
main.py — GestureBot Pro with Webots Connection
Run this AFTER pressing Play in Webots
"""
import cv2
import time
import math
import json
import argparse
import numpy as np
import collections
import socket
import threading

# ── Webots Connection ─────────────────────────────────────────
_ws = None
_wc = False

def connect_webots():
    global _ws, _wc
    try:
        _ws = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        _ws.settimeout(3)
        _ws.connect(("localhost", 5555))
        _ws.settimeout(None)
        _wc = True
        print("[WEBOTS] ✓ Connected to Webots successfully!")
    except Exception as e:
        _wc = False
        print("[WEBOTS] Not connected — " + str(e))
        print("[WEBOTS] Make sure Webots is open and Play is pressed")

def send_webots(joints):
    global _ws, _wc
    if not _wc:
        return
    try:
        msg = json.dumps({"joints": list(joints)}) + "\n"
        _ws.send(msg.encode())
    except Exception:
        _wc = False

# ── MediaPipe ─────────────────────────────────────────────────
try:
    import mediapipe as mp
    MP_OK    = True
    mp_hands = mp.solutions.hands
except ImportError:
    MP_OK = False
    print("ERROR: pip install mediapipe")
    exit()

# ── Constants ─────────────────────────────────────────────────
JOINTS  = ["BASE", "SHOULDER", "ELBOW", "WRIST", "GRIPPER"]
LIMITS  = [(-180,180),(-90,90),(-135,135),(-90,90),(0,90)]
SPEEDS  = [0.5, 1.0, 2.0, 4.0]
JCOLORS = [
    (255, 200,   0),
    (100, 255, 100),
    (0,   180, 255),
    (255,  80, 180),
    (255, 100, 200),
]
GESTURES = {
    "JOINT_UP":   ("JOINT UP",      (50,  230,  50)),
    "JOINT_DOWN": ("JOINT DOWN",    (100, 180, 255)),
    "ROT_LEFT":   ("ROTATE LEFT",   (0,   200, 255)),
    "ROT_RIGHT":  ("ROTATE RIGHT",  (0,   230, 230)),
    "ESTOP":      ("E-STOP",        (0,    50, 255)),
    "GRIP_OPEN":  ("GRIP OPEN",     (50,  255, 150)),
    "GRIP_CLOSE": ("GRIP CLOSE",    (200,  80, 255)),
    "SPEED_UP":   ("SPEED UP",      (0,   140, 255)),
    "HOME":       ("HOME",          (80,  255, 150)),
    "SAVE_WP":    ("SAVE WAYPOINT", (0,   220, 200)),
    "IDLE":       ("IDLE",          (60,   60,  60)),
}

# ── Robot ─────────────────────────────────────────────────────
class Robot:
    def __init__(self):
        self.joints    = [0.0, 45.0, -30.0, 0.0, 20.0]
        self.target    = [0.0, 45.0, -30.0, 0.0, 20.0]
        self.active    = 1
        self.grip_open = True
        self.speed     = 1.0
        self.spd_idx   = 1
        self.estop     = False
        self.waypoints = []
        self.log       = []
        self.cmd_count = 0
        self.replaying = False

    def clamp(self, j, v):
        return max(LIMITS[j][0], min(LIMITS[j][1], v))

    def smooth(self):
        for i in range(5):
            self.joints[i] += (self.target[i] - self.joints[i]) * 0.18

    def execute(self, gesture, delta=3.0):
        if gesture == "IDLE":
            return
        d = delta * self.speed
        if gesture == "ESTOP":
            self.estop = True
            self._log("EMERGENCY STOP")
            return
        if self.estop and gesture != "HOME":
            return
        if   gesture == "JOINT_UP":    self.target[self.active] = self.clamp(self.active, self.target[self.active]+d)
        elif gesture == "JOINT_DOWN":  self.target[self.active] = self.clamp(self.active, self.target[self.active]-d)
        elif gesture == "ROT_RIGHT":   self.target[self.active] = self.clamp(self.active, self.target[self.active]+d)
        elif gesture == "ROT_LEFT":    self.target[self.active] = self.clamp(self.active, self.target[self.active]-d)
        elif gesture == "GRIP_OPEN":
            self.grip_open = True
            self.target[4] = self.clamp(4, self.target[4]-d*2)
        elif gesture == "GRIP_CLOSE":
            self.grip_open = False
            self.target[4] = self.clamp(4, self.target[4]+d*2)
        elif gesture == "SPEED_UP":
            self.spd_idx = (self.spd_idx+1) % len(SPEEDS)
            self.speed   = SPEEDS[self.spd_idx]
            self._log("SPEED -> " + str(self.speed) + "x")
        elif gesture == "HOME":
            self.target = [0.0, 45.0, -30.0, 0.0, 20.0]
            self.estop  = False
            self._log("HOME")
        elif gesture == "SAVE_WP":
            self.waypoints.append(self.joints[:])
            self._log("WAYPOINT " + str(len(self.waypoints)) + " SAVED")
        self.cmd_count += 1

    def _log(self, msg):
        t = time.strftime("%H:%M:%S")
        self.log.append({"time": t, "msg": msg})
        print("[" + t + "] " + msg)

# ── Gesture Classifier ────────────────────────────────────────
class Classifier:
    def __init__(self):
        self.buf  = collections.deque(maxlen=6)
        self.last = "IDLE"

    def classify(self, lm):
        up = [lm[4].x < lm[3].x]
        for tip, pip in [(8,6),(12,10),(16,14),(20,18)]:
            up.append(lm[tip].y < lm[pip].y)
        thumb, idx, mid, ring, pinky = up
        pinch    = math.hypot(lm[4].x-lm[8].x, lm[4].y-lm[8].y)
        go_right = lm[5].x > lm[0].x
        key = "IDLE"
        if not any(up):                                                key = "ESTOP"
        elif all(up):                                                  key = "GRIP_OPEN"
        elif thumb and not idx and not mid and not ring and not pinky: key = "SAVE_WP"
        elif thumb and not idx and not mid and not ring and pinky:     key = "HOME"
        elif not thumb and idx and mid and not ring and not pinky:     key = "SPEED_UP"
        elif pinch < 0.050:                                            key = "GRIP_CLOSE"
        elif not thumb and idx and not mid and not ring and not pinky:
            key = "JOINT_UP" if lm[8].y < lm[0].y-0.08 else "JOINT_DOWN"
        elif idx and not mid and not ring and not pinky:
            key = "ROT_RIGHT" if go_right else "ROT_LEFT"
        self.buf.append(key)
        stable = max(set(self.buf), key=self.buf.count)
        if self.buf.count(stable) >= 4:
            self.last = stable
        return self.last

# ── Drawing ───────────────────────────────────────────────────
def draw_scene(frame, robot, gesture, fps):
    H, W = frame.shape[:2]

    # Dark overlay
    overlay = np.zeros((H, W, 3), dtype=np.uint8)
    overlay[:] = (8, 12, 20)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    # Grid
    grid = frame.copy()
    for x in range(0, W, 50):
        cv2.line(grid, (x,0), (x,H), (0,60,90), 1)
    for y in range(0, H, 50):
        cv2.line(grid, (0,y), (W,y), (0,60,90), 1)
    cv2.addWeighted(grid, 0.15, frame, 0.85, 0, frame)

    # Robot arm
    ARM_X, ARM_Y = int(W*0.72), int(H*0.72)
    draw_robot(frame, robot, ARM_X, ARM_Y)

    # Top bar
    cv2.rectangle(frame, (0,0), (W,58), (5,8,18), -1)
    cv2.line(frame, (0,58), (W,58), (0,180,220), 2)
    cv2.putText(frame, "GESTURE", (14,38), cv2.FONT_HERSHEY_DUPLEX, 0.9, (0,200,255), 1, cv2.LINE_AA)
    cv2.putText(frame, "BOT PRO", (116,38), cv2.FONT_HERSHEY_DUPLEX, 0.9, (255,255,255), 2, cv2.LINE_AA)

    # Webots status
    wc_col = (0,255,100) if _wc else (0,80,255)
    wc_txt = "WEBOTS: CONNECTED" if _wc else "WEBOTS: WAITING"
    cv2.putText(frame, wc_txt, (W//2-90, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.4, wc_col, 1, cv2.LINE_AA)

    fps_col = (0,255,100) if fps>20 else (0,180,255) if fps>12 else (0,80,255)
    cv2.putText(frame, "FPS "+str(round(fps,1)), (W-110,22), cv2.FONT_HERSHEY_SIMPLEX, 0.45, fps_col, 1, cv2.LINE_AA)
    cv2.putText(frame, time.strftime("%H:%M:%S"), (W-110,42), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (50,80,90), 1, cv2.LINE_AA)

    # Gesture panel
    lbl, col = GESTURES.get(gesture, GESTURES["IDLE"])
    cv2.rectangle(frame, (10,68), (240,162), (8,12,22), -1)
    for dx,dy in [(-1,-1),(1,1)]:
        cv2.putText(frame, lbl, (18+dx,118+dy), cv2.FONT_HERSHEY_DUPLEX, 0.62, tuple(int(c*0.3) for c in col), 1, cv2.LINE_AA)
    cv2.putText(frame, lbl, (18,118), cv2.FONT_HERSHEY_DUPLEX, 0.62, col, 1, cv2.LINE_AA)
    cv2.putText(frame, "ACTIVE GESTURE", (18,85), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (50,80,100), 1, cv2.LINE_AA)
    cv2.rectangle(frame, (18,142), (228,150), (15,20,30), -1)
    cv2.rectangle(frame, (18,142), (18+int(210*0.88),150), col, -1)

    # Joint panel
    rx = W-200
    cv2.rectangle(frame, (rx,68), (W-8,218), (8,12,22), -1)
    cv2.putText(frame, "JOINT STATUS", (rx+8,84), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (50,90,110), 1, cv2.LINE_AA)
    for i,(name,val) in enumerate(zip(JOINTS, robot.joints)):
        y = 100+i*24
        lo,hi = LIMITS[i]
        pct   = (val-lo)/(hi-lo)
        col2  = JCOLORS[i] if not robot.estop else (0,50,200)
        pre   = ">" if i==robot.active else " "
        cv2.putText(frame, pre+name, (rx+8,y+8), cv2.FONT_HERSHEY_SIMPLEX, 0.32, col2, 1, cv2.LINE_AA)
        cv2.rectangle(frame, (rx+75,y), (rx+182,y+8), (15,20,30), -1)
        fw = int(107*pct)
        if fw > 0:
            cv2.rectangle(frame, (rx+75,y), (rx+75+fw,y+8), col2, -1)
        cv2.rectangle(frame, (rx+75,y), (rx+182,y+8), (30,50,60), 1)
        cv2.putText(frame, str(round(val))+"d", (rx+185,y+8), cv2.FONT_HERSHEY_SIMPLEX, 0.27, col2, 1, cv2.LINE_AA)

    # Bottom bar
    cv2.rectangle(frame, (0,H-42), (W,H), (5,8,18), -1)
    cv2.line(frame, (0,H-42), (W,H-42), (0,100,140), 1)
    gc  = (50,255,150) if robot.grip_open else (200,80,255)
    sc2 = (0,60,255) if robot.estop else (0,200,100)
    st  = "E-STOP" if robot.estop else "RUNNING"
    items = [
        ("SPD",   str(robot.speed)+"x",                    (0,200,255), 14),
        ("WP",    str(len(robot.waypoints)),                (0,200,180), 110),
        ("GRIP",  "OPEN" if robot.grip_open else "CLOSED", gc,          175),
        ("JOINT", JOINTS[robot.active]+" [1-5]",           (80,120,150),290),
        ("",      st,                                       sc2,         W-105),
    ]
    for label,val,col3,x in items:
        if label:
            cv2.putText(frame, label+":", (x,H-24), cv2.FONT_HERSHEY_SIMPLEX, 0.28, (50,80,100), 1, cv2.LINE_AA)
        cv2.putText(frame, val, (x,H-10), cv2.FONT_HERSHEY_SIMPLEX, 0.38, col3, 1, cv2.LINE_AA)

    # E-STOP overlay
    if robot.estop:
        ov2 = frame.copy()
        cv2.rectangle(ov2, (0,0), (W,H), (0,0,80), -1)
        cv2.addWeighted(ov2, 0.25, frame, 0.75, 0, frame)
        cv2.rectangle(frame, (0,0), (W,H), (0,0,255), 4)
        alpha = abs(math.sin(time.time()*3))
        ec = (int(50+alpha*200), 0, 255)
        tw = cv2.getTextSize("EMERGENCY STOP", cv2.FONT_HERSHEY_DUPLEX, 0.9, 2)[0][0]
        cv2.putText(frame, "EMERGENCY STOP", (W//2-tw//2, H//2), cv2.FONT_HERSHEY_DUPLEX, 0.9, ec, 2, cv2.LINE_AA)
        cv2.putText(frame, "Show CALL-ME sign to reset", (W//2-130, H//2+30), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (100,100,200), 1, cv2.LINE_AA)

def draw_robot(frame, robot, ox, oy):
    SEG = [0, 115, 95, 70, 50]
    pts = [(ox, oy)]
    angle = -math.pi/2
    for i in range(1,5):
        if i==1: angle += robot.joints[0]*math.pi/180*0.4
        else:    angle += robot.joints[i-1]*math.pi/180
        pts.append((int(pts[-1][0]+SEG[i]*math.cos(angle)), int(pts[-1][1]+SEG[i]*math.sin(angle))))

    for i in range(1,len(pts)):
        cv2.line(frame, (pts[i-1][0]+4,pts[i-1][1]+4), (pts[i][0]+4,pts[i][1]+4), (0,0,0), 18, cv2.LINE_AA)

    for i in range(1,len(pts)):
        col    = (0,50,200) if robot.estop else JCOLORS[i-1]
        active = (i-1==robot.active)
        thick  = 14 if active else 10
        for t,a in [(thick+8,0.15),(thick+4,0.3),(thick,1.0)]:
            c = tuple(int(x*a) for x in col)
            cv2.line(frame, pts[i-1], pts[i], c, t, cv2.LINE_AA)
        cv2.line(frame, pts[i-1], pts[i], (220,240,255), 1, cv2.LINE_AA)

    for i in range(len(pts)-1):
        col    = (0,50,200) if robot.estop else JCOLORS[i]
        active = (i==robot.active)
        r      = 11 if active else 8
        cv2.circle(frame, pts[i], r+4, col, 1, cv2.LINE_AA)
        for rad,a in [(r+8,0.12),(r+4,0.25),(r,1.0)]:
            c = tuple(int(x*a) for x in col)
            cv2.circle(frame, pts[i], rad, c, -1, cv2.LINE_AA)
        cv2.circle(frame, pts[i], r//2, (220,240,255), -1, cv2.LINE_AA)
        if active:
            cv2.putText(frame, JOINTS[i], (pts[i][0]+12,pts[i][1]-8), cv2.FONT_HERSHEY_SIMPLEX, 0.35, col, 1, cv2.LINE_AA)

    ex,ey = pts[-1]
    gc  = (50,255,150) if robot.grip_open else (200,80,255)
    gw  = 16 if robot.grip_open else 5
    for p in [(ex-gw,ey+22),(ex+gw,ey+22)]:
        for t,a in [(8,0.15),(5,0.3),(3,1.0)]:
            c = tuple(int(x*a) for x in gc)
            cv2.line(frame,(ex,ey),p,c,t,cv2.LINE_AA)
    cv2.circle(frame,(ex,ey),6,gc,-1,cv2.LINE_AA)

    cv2.rectangle(frame,(ox-30,oy),(ox+30,oy+16),(20,30,50),-1)
    cv2.rectangle(frame,(ox-30,oy),(ox+30,oy+16),JCOLORS[0],2)

    for wi,wp in enumerate(robot.waypoints[-5:]):
        wpts = [(ox,oy)]
        wa   = -math.pi/2
        for j in range(1,5):
            if j==1: wa += wp[0]*math.pi/180*0.4
            else:    wa += wp[j-1]*math.pi/180
            wpts.append((int(wpts[-1][0]+SEG[j]*math.cos(wa)),int(wpts[-1][1]+SEG[j]*math.sin(wa))))
        wee   = wpts[-1]
        pulse = abs(math.sin(time.time()*3+wi))
        r     = int(5+pulse*4)
        cv2.circle(frame,wee,r+6,(0,180,180),1,cv2.LINE_AA)
        cv2.circle(frame,wee,r,(0,255,220),-1,cv2.LINE_AA)
        cv2.putText(frame,"WP"+str(len(robot.waypoints)-4+wi),(wee[0]+8,wee[1]-6),cv2.FONT_HERSHEY_SIMPLEX,0.3,(0,255,220),1,cv2.LINE_AA)

# ── MAIN ─────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default=0)
    args = ap.parse_args()
    try:    src = int(args.source)
    except: src = args.source

    robot = Robot()
    clf   = Classifier()

    # Connect to Webots
    connect_webots()

    # PyBullet (optional)
    sim_ok = False
    try:
        from robot_sim import RobotSimulator
        sim    = RobotSimulator()
        sim_ok = sim.start()
        if sim_ok:
            print("[SIM] PyBullet ready")
    except Exception as e:
        print("[INFO] PyBullet not available: " + str(e))

    # Open camera
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print("[ERROR] Camera not found. Try --source 1")
        return

    hands_model = mp_hands.Hands(
        max_num_hands=1,
        min_detection_confidence=0.70,
        min_tracking_confidence=0.60
    )

    fc, fps, ft = 0, 0.0, time.time()
    last_exec   = {}
    COOLDOWN    = 0.12
    gesture     = "IDLE"

    print("\n==========================================")
    print("  GestureBot Pro + Webots UR5e")
    print("  Keys: 1-5=Joint  R=Replay  Q=Quit")
    print("==========================================\n")

    def do_replay():
        if not robot.waypoints or robot.replaying: return
        robot.replaying = True
        for i,wp in enumerate(robot.waypoints):
            print("[REPLAY] Waypoint "+str(i+1))
            for j in range(5): robot.target[j] = wp[j]
            time.sleep(1.8)
        robot.replaying = False

    while True:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.flip(frame, 1)

        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands_model.process(rgb)
        gesture       = "IDLE"
        hand_visible  = False

        if result.multi_hand_landmarks:
            hand_visible = True
            hl  = result.multi_hand_landmarks[0]
            lm  = hl.landmark
            H2,W2 = frame.shape[:2]

            for conn in mp_hands.HAND_CONNECTIONS:
                p1 = lm[conn[0]]
                p2 = lm[conn[1]]
                cv2.line(frame,(int(p1.x*W2),int(p1.y*H2)),(int(p2.x*W2),int(p2.y*H2)),(0,120,160),2,cv2.LINE_AA)
            for i,point in enumerate(lm):
                px,py = int(point.x*W2),int(point.y*H2)
                col   = (0,220,255) if i in [4,8,12,16,20] else (0,160,200)
                r     = 5 if i in [4,8,12,16,20] else 3
                cv2.circle(frame,(px,py),r+2,(0,40,60),-1)
                cv2.circle(frame,(px,py),r,col,-1,cv2.LINE_AA)

            gesture = clf.classify(lm)
            now     = time.time()
            if gesture != "IDLE" and now-last_exec.get(gesture,0) >= COOLDOWN:
                robot.execute(gesture)
                last_exec[gesture] = now

        robot.smooth()

        # Send to Webots
        send_webots(robot.joints)

        # Sync PyBullet
        if sim_ok:
            sim.update_joints(robot.joints)
            sim.step()

        if not hand_visible:
            H2,W2 = frame.shape[:2]
            alpha = abs(math.sin(time.time()*1.5))*0.6+0.2
            col   = (int(alpha*80),int(alpha*120),int(alpha*160))
            cv2.putText(frame,"SHOW YOUR HAND",(W2//2-130,H2//2+100),cv2.FONT_HERSHEY_SIMPLEX,0.65,col,1,cv2.LINE_AA)

        fc += 1
        if fc % 10 == 0:
            fps = 10.0/(time.time()-ft+0.001)
            ft  = time.time()

        draw_scene(frame, robot, gesture, fps)
        cv2.imshow("GestureBot Pro — Virtual Teach Pendant", frame)

        key = cv2.waitKey(1) & 0xFF
        if   key == ord("q"): break
        elif key == ord("1"): robot.active=0; print("[JOINT] BASE")
        elif key == ord("2"): robot.active=1; print("[JOINT] SHOULDER")
        elif key == ord("3"): robot.active=2; print("[JOINT] ELBOW")
        elif key == ord("4"): robot.active=3; print("[JOINT] WRIST")
        elif key == ord("5"): robot.active=4; print("[JOINT] GRIPPER")
        elif key == ord("r"):
            t = threading.Thread(target=do_replay, daemon=True)
            t.start()
        elif key == ord("s"):
            fn = "snap_"+str(int(time.time()))+".jpg"
            cv2.imwrite(fn,frame)
            print("[SNAP] "+fn)

    cap.release()
    cv2.destroyAllWindows()
    if sim_ok: sim.stop()
    with open("session_log.json","w") as f:
        json.dump(robot.log,f,indent=2)
    print("[DONE] Commands: "+str(robot.cmd_count))

if __name__ == "__main__":
    main()
