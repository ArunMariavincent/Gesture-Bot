"""
robot_arm.py
Stores robot state and executes gesture commands.
This is the robot's brain and memory.
"""
import datetime

# Names of the 5 joints
JOINTS = ["BASE", "SHOULDER", "ELBOW", "WRIST", "GRIPPER"]

# Min and max angle allowed for each joint (degrees)
LIMITS = [
    (-180, 180),   # BASE can rotate fully
    (-90,   90),   # SHOULDER
    (-135, 135),   # ELBOW
    (-90,   90),   # WRIST
    (0,     90),   # GRIPPER open to closed
]

# Available speed multipliers
SPEEDS = [0.5, 1.0, 2.0, 4.0]


class RobotArm:
    """
    Represents the state of a 5-joint robot arm.
    Receives gesture commands and updates joint angles.
    """

    def __init__(self):
        # Starting angles for each joint
        self.joints    = [0.0, 45.0, -30.0, 0.0, 20.0]

        # Which joint your gestures currently control (0=BASE, 1=SHOULDER etc)
        self.active    = 0

        self.grip_open = True
        self.speed     = 1.0
        self.spd_idx   = 1
        self.estop     = False

        # List of saved positions (each is a copy of self.joints)
        self.waypoints = []

        # Full history log of every command
        self.log       = []
        self.cmd_count = 0

    def clamp(self, j, value):
        """Makes sure joint angle never goes beyond its limits."""
        lo, hi = LIMITS[j]
        return max(lo, min(hi, value))

    def move(self, delta):
        """Moves the active joint by delta degrees."""
        if self.estop:
            return
        j = self.active
        self.joints[j] = self.clamp(j, self.joints[j] + delta * self.speed)

    def home(self):
        """Returns all joints to starting position."""
        self.joints = [0.0, 45.0, -30.0, 0.0, 20.0]
        self.estop  = False

    def execute(self, gesture, delta=2.2):
        """
        Receives a gesture key and updates robot state.
        This is called every frame from main.py.
        """
        if gesture == "IDLE":
            return

        # Emergency stop overrides everything
        if gesture == "ESTOP":
            self.estop = True
            self._log("EMERGENCY STOP")
            return

        # Block all commands when stopped except HOME
        if self.estop and gesture != "HOME":
            return

        d = delta * self.speed

        if gesture == "JOINT_UP":
            self.move(+d)

        elif gesture == "JOINT_DOWN":
            self.move(-d)

        elif gesture == "ROT_RIGHT":
            self.move(+d)

        elif gesture == "ROT_LEFT":
            self.move(-d)

        elif gesture == "GRIP_OPEN":
            self.grip_open = True
            self.joints[4] = self.clamp(4, self.joints[4] - d * 2)

        elif gesture == "GRIP_CLOSE":
            self.grip_open = False
            self.joints[4] = self.clamp(4, self.joints[4] + d * 2)

        elif gesture == "SPEED_UP":
            self.spd_idx = (self.spd_idx + 1) % len(SPEEDS)
            self.speed   = SPEEDS[self.spd_idx]
            self._log("SPEED changed to " + str(self.speed) + "x")

        elif gesture == "HOME":
            self.home()
            self._log("RETURNED TO HOME")

        elif gesture == "SAVE_WP":
            # Save a copy of current joint angles as a waypoint
            self.waypoints.append(self.joints[:])
            self._log("WAYPOINT " + str(len(self.waypoints)) + " SAVED")

        self.cmd_count += 1

    def _log(self, message):
        """Records every command with timestamp."""
        t     = datetime.datetime.now().strftime("%H:%M:%S")
        entry = {
            "time":   t,
            "msg":    message,
            "angles": [round(j, 1) for j in self.joints]
        }
        self.log.append(entry)
        if len(self.log) > 200:
            self.log = self.log[-200:]
        print("[" + t + "] " + message)