"""
gesture_controller.py
Runs inside Webots. Receives joint angles from GestureBot via socket.
"""
import socket
import json
import threading
import math
from controller import Robot

robot     = Robot()
timestep  = int(robot.getBasicTimeStep())

JOINT_NAMES = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]

motors = []
for name in JOINT_NAMES:
    m = robot.getDevice(name)
    m.setPosition(float("inf"))
    m.setVelocity(0.8)
    motors.append(m)

# Start with a nice default pose
targets = [0.0, -1.57, 1.57, -1.57, -1.57, 0.0]
lock    = threading.Lock()

def map_to_webots(joints_deg):
    """
    Convert our 5 GestureBot joint angles (degrees)
    to 6 UR5e joint angles (radians)
    """
    j = [math.radians(a) for a in joints_deg]
    return [
        j[0],          # BASE     -> shoulder_pan
        j[1] - 1.57,   # SHOULDER -> shoulder_lift
        j[2] + 1.57,   # ELBOW    -> elbow
        j[3] - 1.57,   # WRIST    -> wrist_1
        -1.57,         # wrist_2  -> fixed
        j[4] * 0.05,   # GRIPPER  -> wrist_3
    ]

def server_thread():
    global targets
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("localhost", 5555))
    srv.listen(1)
    print("[WEBOTS] Listening on port 5555 ...")

    while True:
        try:
            conn, _ = srv.accept()
            print("[WEBOTS] GestureBot connected!")
            buf = ""
            while True:
                data = conn.recv(512)
                if not data:
                    break
                buf += data.decode()
                while "\n" in buf:
                    line, buf = buf.split("\n", 1)
                    try:
                        msg = json.loads(line)
                        if "joints" in msg:
                            new_targets = map_to_webots(msg["joints"])
                            with lock:
                                targets[:] = new_targets
                    except Exception:
                        pass
            conn.close()
            print("[WEBOTS] GestureBot disconnected")
        except Exception as e:
            print("[WEBOTS] Error: " + str(e))

t = threading.Thread(target=server_thread, daemon=True)
t.start()
print("[WEBOTS] Controller ready — waiting for hand gestures")

while robot.step(timestep) != -1:
    with lock:
        current = targets[:]
    for i, motor in enumerate(motors):
        motor.setPosition(current[i])
