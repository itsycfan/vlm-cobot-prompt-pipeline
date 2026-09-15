"""Layer 4 CGC MoveJ Planner: Robot configuration, joint-space path planning, safety validation, and socket-based MoveJ controller for UR10."""

import math
import re
import socket
import time
from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class JointLimits:
    min_deg: float
    max_deg: float
    max_speed_deg_s: float


@dataclass
class RobotConfig:
    ip: str
    command_port: int
    default_joint_acc_rad_s2: float
    default_joint_vel_rad_s: float
    joint_limits: List[JointLimits]
    named_positions_deg: Dict[str, List[float]]
    prepare_position_name: str


ROBOT_CONFIG = RobotConfig(
    ip="10.10.220.251",
    command_port=30003,
    default_joint_acc_rad_s2=0.5,
    default_joint_vel_rad_s=0.2,
    joint_limits=[
        JointLimits(min_deg=-363.0, max_deg=363.0, max_speed_deg_s=131.0),
        JointLimits(min_deg=-363.0, max_deg=363.0, max_speed_deg_s=131.0),
        JointLimits(min_deg=-363.0, max_deg=363.0, max_speed_deg_s=191.0),
        JointLimits(min_deg=-363.0, max_deg=363.0, max_speed_deg_s=191.0),
        JointLimits(min_deg=-363.0, max_deg=363.0, max_speed_deg_s=191.0),
        JointLimits(min_deg=-363.0, max_deg=363.0, max_speed_deg_s=191.0),
    ],
    named_positions_deg={
        "Initial": [-88.52, -50.63, -142.92, -76.32, -90.03, 0.21],
        "prepare": [-32.03, -109.59, -105.20, -55.14, -90.18, -56.26],
        "point_A_long_bolt": [-10.19, -141.86, -32.15, -95.95, -90.20, -78.12],
        "point_B_fan": [-13.11, -138.45, -36.11, -95.39, -90.20, -75.21],
        "point_C_orange": [-21.17, -88.22, -108.61, -73.10, -90.16, -67.15],
        "point_D_fan_box": [-11.63, -139.92, -34.22, -95.82, -90.20, -76.70],
    },
    prepare_position_name="prepare",
)


def deg_to_rad_list(q_deg: List[float]) -> List[float]:
    return [math.radians(v) for v in q_deg]


def rad_to_deg_list(q_rad: List[float]) -> List[float]:
    return [math.degrees(v) for v in q_rad]


@dataclass
class JointWaypoint:
    q_rad: List[float]  # 6 joint angles in radians
    name: Optional[str] = None


@dataclass
class PathValidationResult:
    is_safe: bool
    messages: List[str]


class MoveJPlanner:
    def __init__(self):
        self.config = ROBOT_CONFIG

    def plan_path(self, current_q_rad: List[float], target_q_deg: List[float], 
                  use_prepare: bool = True, target_name: Optional[str] = None) -> List[JointWaypoint]:
        """Build path: current -> prepare -> target."""
        if len(current_q_rad) != 6 or len(target_q_deg) != 6:
            raise ValueError("Both current_q_rad and target_q_deg must have 6 elements")

        path = [JointWaypoint(q_rad=current_q_rad, name="current")]
        
        # Add prepare position if enabled and different from current
        if use_prepare and self.config.prepare_position_name in self.config.named_positions_deg:
            prepare_rad = deg_to_rad_list(self.config.named_positions_deg[self.config.prepare_position_name])
            if self._joint_distance(current_q_rad, prepare_rad) > math.radians(1.0):
                path.append(JointWaypoint(q_rad=prepare_rad, name="prepare"))
        
        path.append(JointWaypoint(q_rad=deg_to_rad_list(target_q_deg), name=target_name or "target"))
        return path

    def validate_path(self, path: List[JointWaypoint]) -> PathValidationResult:
        """Validate path: joint limits and speed checks."""
        if not path:
            return PathValidationResult(is_safe=False, messages=["Empty path"])

        messages = []
        is_safe = True
        
        # Check joint position limits
        for idx, waypoint in enumerate(path):
            q_deg = rad_to_deg_list(waypoint.q_rad)
            for j, (q, limits) in enumerate(zip(q_deg, self.config.joint_limits)):
                if q < limits.min_deg or q > limits.max_deg:
                    is_safe = False
                    messages.append(f"Waypoint {idx} ('{waypoint.name or 'unnamed'}'): Joint {j+1} angle {q:.2f}° outside limits [{limits.min_deg:.1f}, {limits.max_deg:.1f}]°")
        
        # Check joint speed between waypoints (quintic time-scaling: v_peak ≈ 1.875 * Δq / T)
        approx_segment_time_s = 2.0
        for i in range(1, len(path)):
            q_prev_deg = rad_to_deg_list(path[i - 1].q_rad)
            q_curr_deg = rad_to_deg_list(path[i].q_rad)
            for j, (q_prev, q_curr, limits) in enumerate(zip(q_prev_deg, q_curr_deg, self.config.joint_limits)):
                v_peak = 1.875 * abs(q_curr - q_prev) / approx_segment_time_s
                if v_peak > limits.max_speed_deg_s:
                    is_safe = False
                    messages.append(f"Segment {i-1}->{i}: Joint {j+1} peak speed {v_peak:.1f}°/s exceeds limit {limits.max_speed_deg_s:.1f}°/s")

        return PathValidationResult(is_safe=is_safe, messages=messages)

    @staticmethod
    def _joint_distance(q1_rad: List[float], q2_rad: List[float]) -> float:
        return math.sqrt(sum((a - b) ** 2 for a, b in zip(q1_rad, q2_rad)))

    def build_time_profile(self, path: List[JointWaypoint], segment_time: float = 2.0, dt: float = 0.05) -> dict:
        """Build time profile using quintic time-scaling: s(τ) = 10τ³ - 15τ⁴ + 6τ⁵."""
        if len(path) < 2:
            raise ValueError("Need at least 2 waypoints to build a profile")

        times = []
        joints_deg = [[] for _ in range(6)]
        joint_vel_deg_s = [[] for _ in range(6)]
        t_global = 0.0
        steps_per_segment = max(1, int(segment_time / dt))

        for seg_idx in range(len(path) - 1):
            q0, q1 = path[seg_idx].q_rad, path[seg_idx + 1].q_rad
            for step in range(steps_per_segment):
                tau = step / steps_per_segment
                s_tau = 10.0 * tau**3 - 15.0 * tau**4 + 6.0 * tau**5
                ds_dtau = 30.0 * tau**2 - 60.0 * tau**3 + 30.0 * tau**4
                times.append(t_global)
                for j in range(6):
                    dq = q1[j] - q0[j]
                    joints_deg[j].append(math.degrees(q0[j] + s_tau * dq))
                    joint_vel_deg_s[j].append(math.degrees(ds_dtau * dq / segment_time))
                t_global += dt

        # Append final waypoint
        times.append(t_global)
        q_last = path[-1].q_rad
        for j in range(6):
            joints_deg[j].append(math.degrees(q_last[j]))
            joint_vel_deg_s[j].append(0.0)

        return {"time": times, "joints_deg": joints_deg, "joint_vel_deg_s": joint_vel_deg_s}


@dataclass
class MoveJStatus:
    connected: bool
    last_error: Optional[str] = None


class MoveJSocketController:
    def __init__(self, ip: Optional[str] = None, command_port: Optional[int] = None):
        self.ip = ip or ROBOT_CONFIG.ip
        self.command_port = command_port or ROBOT_CONFIG.command_port
        self.sock: Optional[socket.socket] = None
        self.connected: bool = False

    def connect(self, timeout: float = 5.0) -> bool:
        """Connect to UR controller via TCP socket. No commands sent on connection."""
        try:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.sock.settimeout(timeout)
            self.sock.connect((self.ip, self.command_port))
            self.connected = True
            return True
        except Exception as e:
            self.connected = False
            self.sock = None
            print(f"[MoveJSocketController] ✗ Connection error: {e}")
            return False

    def disconnect(self):
        try:
            if self.sock:
                self.sock.close()
        except Exception:
            pass
        finally:
            self.sock = None
            self.connected = False

    def get_status(self) -> MoveJStatus:
        return MoveJStatus(connected=self.connected)

    def _send_raw(self, cmd: str):
        if not self.connected or not self.sock:
            raise RuntimeError("Socket not connected")
        if not cmd.endswith("\n"):
            cmd += "\n"
        self.sock.sendall(cmd.encode("utf-8"))

    def _send_with_response(self, cmd: str, wait_time: float = 0.1) -> str:
        if not self.connected or not self.sock:
            raise RuntimeError("Socket not connected")
        if not cmd.endswith("\n"):
            cmd += "\n"
        self.sock.sendall(cmd.encode("utf-8"))
        time.sleep(wait_time)
        self.sock.settimeout(1.0)
        response = b""
        try:
            while True:
                chunk = self.sock.recv(1024)
                if not chunk:
                    break
                response += chunk
                if b"\n" in response or b"]" in response:
                    break
        except socket.timeout:
            pass
        finally:
            self.sock.settimeout(5.0)
        return response.decode("utf-8", errors="ignore").strip()

    def get_current_joints_rad(self) -> Optional[List[float]]:
        """Read current joint positions in radians via URScript."""
        if not self.connected or not self.sock:
            return None
        try:
            text = self._send_with_response("get_actual_joint_positions()")
            match = re.search(r"\[([-\d.,\s]+)\]", text)
            if not match:
                print(f"[MoveJSocketController] Could not parse joint response: {text!r}")
                return None
            values = [float(x.strip()) for x in match.group(1).split(",")]
            if len(values) != 6:
                print(f"[MoveJSocketController] Unexpected number of joints ({len(values)} instead of 6)")
                return None
            return values
        except Exception as e:
            print(f"[MoveJSocketController] Error reading joints: {e}")
            return None

    def build_movej_command(self, q_rad: List[float], a: float, v: float, t: float = 0.0, r: float = 0.0) -> str:
        if len(q_rad) != 6:
            raise ValueError("q_rad must have 6 elements")
        q_str = ", ".join(f"{q:.6f}" for q in q_rad)
        return f"movej([{q_str}], a={a:.3f}, v={v:.3f}, t={t:.3f}, r={r:.3f})\n"

    def movej(self, q_rad: List[float], a: Optional[float] = None, v: Optional[float] = None, 
              r: float = 0.0, wait_time: float = 5.0) -> bool:
        """Send movej command and wait."""
        if not self.connected or not self.sock:
            print("[MoveJSocketController] Not connected")
            return False
        a = a if a is not None else ROBOT_CONFIG.default_joint_acc_rad_s2
        v = v if v is not None else ROBOT_CONFIG.default_joint_vel_rad_s
        try:
            cmd = self.build_movej_command(q_rad=q_rad, a=a, v=v, r=r)
            print(f"[MoveJSocketController] Sending: {cmd.strip()}")
            self._send_raw(cmd)
            time.sleep(wait_time)
            return True
        except Exception as e:
            print(f"[MoveJSocketController] Error in movej: {e}")
            return False

    def execute_joint_path(self, path: List[JointWaypoint], a: Optional[float] = None, 
                          v: Optional[float] = None, segment_wait: float = 5.0) -> bool:
        """Execute path sequentially with movej."""
        if not path or not self.connected or not self.sock:
            print("[MoveJSocketController] Empty path or not connected")
            return False
        a = a if a is not None else ROBOT_CONFIG.default_joint_acc_rad_s2
        v = v if v is not None else ROBOT_CONFIG.default_joint_vel_rad_s
        print(f"[MoveJSocketController] Executing path with {len(path)} waypoints (a={a:.3f} rad/s², v={v:.3f} rad/s)")
        for idx, wp in enumerate(path):
            label = wp.name or f"waypoint_{idx}"
            print(f"  -> Moving to {label} (index {idx})")
            if not self.movej(q_rad=wp.q_rad, a=a, v=v, r=0.0, wait_time=segment_wait):
                print(f"[MoveJSocketController] ✗ Failed at waypoint {idx} ({label})")
                return False
        print("[MoveJSocketController] ✓ Path execution finished")
        return True


def main():
    """Main flow for independent testing of Layer4CGC_movej_planner."""
    print("=" * 60)
    print("Layer4CGC MoveJ Planner Test")
    print("=" * 60)
    
    # Test 1: Configuration
    print("\n[Test 1] Robot Configuration")
    print(f"IP: {ROBOT_CONFIG.ip}, Port: {ROBOT_CONFIG.command_port}")
    print(f"Default acc: {ROBOT_CONFIG.default_joint_acc_rad_s2} rad/s², vel: {ROBOT_CONFIG.default_joint_vel_rad_s} rad/s")
    print(f"Named positions: {list(ROBOT_CONFIG.named_positions_deg.keys())}")
    
    # Test 2: Utility functions
    print("\n[Test 2] Utility Functions")
    test_deg = [90.0, -45.0, 30.0, 0.0, -90.0, 180.0]
    test_rad = deg_to_rad_list(test_deg)
    test_deg_back = rad_to_deg_list(test_rad)
    print(f"deg_to_rad: {test_deg} -> {[f'{r:.3f}' for r in test_rad]}")
    print(f"rad_to_deg: {[f'{r:.3f}' for r in test_rad]} -> {[f'{d:.2f}' for d in test_deg_back]}")
    
    # Test 3: Path planning
    print("\n[Test 3] Path Planning")
    planner = MoveJPlanner()
    current_rad = deg_to_rad_list(ROBOT_CONFIG.named_positions_deg["Initial"])
    target_deg = ROBOT_CONFIG.named_positions_deg["point_A_long_bolt"]
    path = planner.plan_path(current_rad, target_deg, use_prepare=True, target_name="point_A")
    print(f"Planned path with {len(path)} waypoints:")
    for i, wp in enumerate(path):
        q_deg = rad_to_deg_list(wp.q_rad)
        print(f"  [{i}] {wp.name}: {[f'{q:.2f}' for q in q_deg]}")
    
    # Test 4: Path validation
    print("\n[Test 4] Path Validation")
    validation = planner.validate_path(path)
    print(f"Path is safe: {validation.is_safe}")
    if validation.messages:
        print("Messages:")
        for msg in validation.messages:
            print(f"  - {msg}")
    
    # Test 5: Time profile generation
    print("\n[Test 5] Time Profile Generation")
    try:
        profile = planner.build_time_profile(path, segment_time=2.0, dt=0.1)
        print(f"Generated profile with {len(profile['time'])} time points")
        print(f"Time range: {profile['time'][0]:.2f}s to {profile['time'][-1]:.2f}s")
        print(f"Joint 1 sample: {profile['joints_deg'][0][0]:.2f}° -> {profile['joints_deg'][0][-1]:.2f}°")
    except Exception as e:
        print(f"Error generating profile: {e}")
    
    # Test 6: Controller (connection test only, no actual connection)
    print("\n[Test 6] Controller Initialization")
    controller = MoveJSocketController()
    print(f"Controller initialized: IP={controller.ip}, Port={controller.command_port}")
    print(f"Connection status: {controller.get_status().connected}")
    print("Note: Actual connection test skipped (requires robot connection)")
    
    print("\n" + "=" * 60)
    print("All tests completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
