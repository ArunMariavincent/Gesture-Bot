"""
hand_sender.py — runs on WINDOWS
Detects hand gestures and sends joint angles to Linux ROS via ZMQ
"""
import cv2
import math
import time
import json
import zmq
import collections

try:
    import mediapipe as mp
    mp_hands = mp.solutions.hands
except ImportError:
    print("ERROR: pip install mediapipe")
    exit()

SPEEDS = [0.5,1.0,2.0,4.0]
LIMITS = [(-3.14,3.14),(-1.57,1.57),(-2.35,2.35),(-1.57,1.57),(-1.57,1.57),(-1.57,1.57)]

class Classifier:
    def __init__(self):
        self.buf  = collections.deque(maxlen=6)
        self.last = "IDLE"
    def classify(self, lm):
        up = [lm[4].x < lm[3].x]
        for tip,pip in [(8,6),(12,10),(16,14),(20,18)]:
            up.append(lm[tip].y < lm[pip].y)
        thumb,idx,mid,ring,pinky = up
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

def clamp(j,v):
    lo,hi=LIMITS[j]
    return max(lo,min(hi,v))

def main():
    # ZMQ setup — sends to Linux
    ctx    = zmq.Context()
    sock   = ctx.socket(zmq.PUB)
    sock.bind("tcp://*:5556")
    print("[ZMQ] Sending on port 5556")
    time.sleep(0.5)

    clf   = Classifier()
    cap   = cv2.VideoCapture(0)
    hands = mp_hands.Hands(max_num_hands=1,
                           min_detection_confidence=0.70,
                           min_tracking_confidence=0.60)

    joints    = [0.0,-1.57,1.57,-1.57,-1.57,0.0]
    target    = [0.0,-1.57,1.57,-1.57,-1.57,0.0]
    active    = 1
    speed     = 0.05
    spd_idx   = 1
    estop     = False
    last_exec = {}
    COOLDOWN  = 0.12

    JNAMES = ["PAN","LIFT","ELBOW","W1","W2","W3"]

    print("\n========================================")
    print("  GestureBot — Windows Hand Sender")
    print("  Show your hand to the camera!")
    print("  Keys: 1-6=Joint  Q=Quit")
    print("========================================\n")

    while True:
        ret, frame = cap.read()
        if not ret: break
        frame = cv2.flip(frame,1)
        H,W   = frame.shape[:2]

        rgb    = cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
        result = hands.process(rgb)
        gesture = "IDLE"

        if result.multi_hand_landmarks:
            hl = result.multi_hand_landmarks[0]
            lm = hl.landmark
            for conn in mp_hands.HAND_CONNECTIONS:
                p1=lm[conn[0]]; p2=lm[conn[1]]
                cv2.line(frame,(int(p1.x*W),int(p1.y*H)),(int(p2.x*W),int(p2.y*H)),(0,120,160),2,cv2.LINE_AA)
            for i,pt in enumerate(lm):
                px,py=int(pt.x*W),int(pt.y*H)
                col=(0,220,255) if i in [4,8,12,16,20] else (0,160,200)
                cv2.circle(frame,(px,py),5 if i in [4,8,12,16,20] else 3,col,-1,cv2.LINE_AA)
            gesture = clf.classify(lm)
            now = time.time()
            if gesture != "IDLE" and now-last_exec.get(gesture,0) >= COOLDOWN:
                d = speed
                if gesture=="ESTOP":   estop=True
                elif gesture=="HOME":  target=[0.0,-1.57,1.57,-1.57,-1.57,0.0]; estop=False
                elif not estop:
                    if gesture=="JOINT_UP":   target[active]=clamp(active,target[active]+d)
                    if gesture=="JOINT_DOWN": target[active]=clamp(active,target[active]-d)
                    if gesture=="ROT_RIGHT":  target[active]=clamp(active,target[active]+d)
                    if gesture=="ROT_LEFT":   target[active]=clamp(active,target[active]-d)
                    if gesture=="SPEED_UP":
                        spd_idx=(spd_idx+1)%len(SPEEDS)
                        speed=SPEEDS[spd_idx]*0.05
                last_exec[gesture]=now

        # Smooth joints
        for i in range(6):
            joints[i]+=(target[i]-joints[i])*0.15

        # Send to Linux via ZMQ
        msg = json.dumps({"joints":joints,"gesture":gesture,"estop":estop})
        sock.send_string(msg)

        # Draw HUD
        cv2.rectangle(frame,(0,0),(W,55),(5,8,18),-1)
        cv2.putText(frame,"GestureBot | Sending to ROS2 Linux",
                    (12,35),cv2.FONT_HERSHEY_DUPLEX,0.7,(0,200,255),1,cv2.LINE_AA)
        COLORS={"JOINT_UP":(50,230,50),"JOINT_DOWN":(100,180,255),
                "ESTOP":(0,50,255),"HOME":(80,255,150),"IDLE":(60,60,60)}
        cv2.putText(frame,gesture,(12,H-16),
                    cv2.FONT_HERSHEY_SIMPLEX,0.7,COLORS.get(gesture,(0,200,255)),2,cv2.LINE_AA)
        cv2.putText(frame,"JOINT: "+JNAMES[active],(W-160,H-16),
                    cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,200,255),1,cv2.LINE_AA)
        if estop:
            cv2.rectangle(frame,(0,0),(W,H),(0,0,255),6)
            cv2.putText(frame,"E-STOP",(W//2-60,H//2),
                        cv2.FONT_HERSHEY_DUPLEX,1.5,(0,0,255),3,cv2.LINE_AA)

        cv2.imshow("GestureBot | Hand Sender", frame)
        key = cv2.waitKey(1) & 0xFF
        if key==ord("q"): break
        elif key==ord("1"): active=0
        elif key==ord("2"): active=1
        elif key==ord("3"): active=2
        elif key==ord("4"): active=3
        elif key==ord("5"): active=4
        elif key==ord("6"): active=5

    cap.release()
    cv2.destroyAllWindows()

if __name__=="__main__":
    main()

