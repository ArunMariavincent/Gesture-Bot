"""
robot_sim.py
PyBullet 3D Robot Simulation.
Opens a 3D window with a real robot arm.
Moves the arm from gesture commands.
Replays saved waypoints automatically.
"""
import time
import math
import threading

try:
    import pybullet as pb
    import pybullet_data
    PB_OK = True
except ImportError:
    PB_OK = False
    print("PyBullet not found. Run: pip install pybullet")


class RobotSimulator:

    def __init__(self):
        self.client     = None
        self.robot_id   = None
        self.joint_ids  = []
        self.ready      = False
        self.waypoints  = []
        self.replaying  = False
        self.mode_text  = None

    def start(self):
        """Opens the 3D PyBullet window and loads the robot."""
        if not PB_OK:
            print("[SIM] PyBullet not available. Skipping 3D window.")
            return False

        # Open the 3D viewer window
        self.client = pb.connect(pb.GUI)

        # Load built-in assets (ground plane, robot models)
        pb.setAdditionalSearchPath(pybullet_data.getDataPath())

        # Turn on gravity
        pb.setGravity(0, 0, -9.81)

        # Load a flat ground
        pb.loadURDF("plane.urdf")

        # Try loading a real robot model
        # PyBullet comes with KUKA and other robots built in
        loaded = False
        models_to_try = [
            ("kuka_iiwa/model.urdf",    "KUKA iiwa"),
            ("franka_panda/panda.urdf", "Franka Panda"),
        ]

        for urdf_path, name in models_to_try:
            try:
                self.robot_id = pb.loadURDF(
                    urdf_path,
                    basePosition=[0, 0, 0],
                    useFixedBase=True
                )
                print("[SIM] Loaded robot: " + name)
                loaded = True
                break
            except Exception:
                continue

        if not loaded:
            print("[SIM] Could not load robot URDF. Check pybullet_data.")
            return False

        # Find all the movable joints (ignore fixed joints)
        num_joints = pb.getNumJoints(self.robot_id)
        self.joint_ids = []
        for j in range(num_joints):
            info = pb.getJointInfo(self.robot_id, j)
            joint_type = info[2]
            if joint_type != pb.JOINT_FIXED:
                self.joint_ids.append(j)

        print("[SIM] Controllable joints: " + str(len(self.joint_ids)))

        # Set a nice camera view angle
        pb.resetDebugVisualizerCamera(
            cameraDistance=1.5,
            cameraYaw=50,
            cameraPitch=-35,
            cameraTargetPosition=[0, 0, 0.4]
        )

        # Add title text floating above the robot
        pb.addUserDebugText(
            "GestureBot Pro  |  Virtual Teach Pendant",
            [0, 0, 1.4],
            textColorRGB=[0, 1, 1],
            textSize=1.4
        )

        # Add mode label
        self.mode_text = pb.addUserDebugText(
            "MODE: TEACHING",
            [0, 0, 1.2],
            textColorRGB=[0, 1, 0],
            textSize=1.2
        )

        self.ready = True
        print("[SIM] 3D simulation ready. Teaching mode active.")
        return True

    def update_joints(self, angles_deg):
        """
        Called every frame from main.py.
        Moves the 3D robot joints to match your gesture commands.
        angles_deg is the list of 5 joint angles from robot_arm.py
        """
        if not self.ready or self.replaying:
            return

        # Drive each joint to the target angle
        joints_to_use = self.joint_ids[:5]
        for i, joint_id in enumerate(joints_to_use):
            if i >= len(angles_deg):
                break
            angle_rad = math.radians(angles_deg[i])
            pb.setJointMotorControl2(
                bodyUniqueId   = self.robot_id,
                jointIndex     = joint_id,
                controlMode    = pb.POSITION_CONTROL,
                targetPosition = angle_rad,
                force          = 500,
                maxVelocity    = 2.5
            )

    def save_waypoint(self, angles_deg):
        """
        Saves current joint angles as a waypoint.
        Called when you show thumbs up gesture.
        Also draws a yellow marker in 3D space.
        """
        if not self.ready:
            return

        wp = angles_deg[:]
        self.waypoints.append(wp)
        num = len(self.waypoints)
        print("[SIM] Waypoint " + str(num) + " saved")

        # Get position of robot's last joint (end effector)
        try:
            link_state = pb.getLinkState(self.robot_id, self.joint_ids[-1])
            pos = list(link_state[0])

            # Draw a floating label at that position
            pb.addUserDebugText(
                "WP" + str(num),
                pos,
                textColorRGB=[1, 1, 0],
                textSize=1.5,
                lifeTime=0
            )

            # Draw a vertical line down to the ground
            pb.addUserDebugLine(
                pos,
                [pos[0], pos[1], 0.0],
                lineColorRGB=[1, 1, 0],
                lineWidth=2,
                lifeTime=0
            )
        except Exception:
            pass

    def replay(self):
        """
        Moves through all saved waypoints automatically.
        This is the REPLAY MODE — the robot runs the taught path.
        Press R in the main window to trigger this.
        """
        if not self.ready:
            print("[SIM] Simulator not ready.")
            return

        if not self.waypoints:
            print("[SIM] No waypoints saved. Teach the robot first using thumbs up gesture.")
            return

        if self.replaying:
            print("[SIM] Already replaying.")
            return

        def _run_replay():
            self.replaying = True

            # Update mode label to REPLAYING
            if self.mode_text is not None:
                pb.addUserDebugText(
                    "MODE: REPLAYING  (" + str(len(self.waypoints)) + " waypoints)",
                    [0, 0, 1.2],
                    textColorRGB=[1, 0.5, 0],
                    textSize=1.2
                )

            print("\n[SIM] ===== REPLAY STARTED =====")
            print("[SIM] Robot will now run through all " + str(len(self.waypoints)) + " saved waypoints.\n")

            for i, wp in enumerate(self.waypoints):
                print("[SIM] Moving to waypoint " + str(i + 1) + " of " + str(len(self.waypoints)))

                # Drive all joints to this waypoint's angles
                for j, joint_id in enumerate(self.joint_ids[:5]):
                    if j >= len(wp):
                        break
                    pb.setJointMotorControl2(
                        bodyUniqueId   = self.robot_id,
                        jointIndex     = joint_id,
                        controlMode    = pb.POSITION_CONTROL,
                        targetPosition = math.radians(wp[j]),
                        force          = 500,
                        maxVelocity    = 1.0   # slower during replay for safety
                    )

                # Wait for robot to finish moving
                time.sleep(1.8)

            print("\n[SIM] ===== REPLAY COMPLETE =====")
            print("[SIM] Back to teaching mode.\n")

            # Reset mode label
            if self.mode_text is not None:
                pb.addUserDebugText(
                    "MODE: TEACHING",
                    [0, 0, 1.2],
                    textColorRGB=[0, 1, 0],
                    textSize=1.2
                )

            self.replaying = False

        # Run in a background thread so the camera feed keeps working
        thread = threading.Thread(target=_run_replay)
        thread.daemon = True
        thread.start()

    def step(self):
        """Advances the physics simulation by one step. Call every frame."""
        if self.ready:
            pb.stepSimulation()

    def stop(self):
        """Closes the 3D window cleanly."""
        if self.ready:
            pb.disconnect()
            print("[SIM] Simulation closed.")