"""
Layer 4 CGC - MoveJ Socket Controller

Minimal, self-contained Socket-based MoveJ controller for UR10.
This module bypasses all previous TCP/movel logic and focuses purely
on joint-space MoveJ execution using raw URScript commands.
"""

import math
import socket
import time
from dataclasses import dataclass
from typing import List, Optional

from Layer4CGC_movej_config import ROBOT_CONFIG
from Layer4CGC_movej_planner import JointWaypoint


@dataclass
class MoveJStatus:
    """Simple status snapshot for MoveJ controller."""

    connected: bool
    last_error: Optional[str] = None


class MoveJSocketController:
    """Raw-socket MoveJ controller using URScript movej commands."""

    def __init__(self, ip: Optional[str] = None, command_port: Optional[int] = None):
        self.ip = ip or ROBOT_CONFIG.ip
        self.command_port = command_port or ROBOT_CONFIG.command_port
        self.sock: Optional[socket.socket] = None
        self.connected: bool = False

    # ------------------------------------------------------------------
    # Connection management
    # ------------------------------------------------------------------
    def connect(self, timeout: float = 5.0) -> bool:
        """Connect to the UR controller via TCP socket."""
        try:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.sock.settimeout(timeout)
            self.sock.connect((self.ip, self.command_port))
            self.connected = True

            # Optional connection test
            try:
                self._send_raw('textmsg("MoveJ socket connection OK")\n')
            except Exception:
                pass

            return True
        except Exception as e:
            self.connected = False
            self.sock = None
            print(f"[MoveJSocketController] ✗ Connection error: {e}")
            return False

    def disconnect(self):
        """Close TCP connection."""
        try:
            if self.sock:
                self.sock.close()
        except Exception:
            pass
        finally:
            self.sock = None
            self.connected = False

    def get_status(self) -> MoveJStatus:
        """Return a very simple connection status."""
        return MoveJStatus(connected=self.connected)

    # ------------------------------------------------------------------
    # Low-level helpers
    # ------------------------------------------------------------------
    def _send_raw(self, cmd: str):
        """Send a raw URScript command string (no response expected)."""
        if not self.connected or not self.sock:
            raise RuntimeError("Socket not connected")
        if not cmd.endswith("\n"):
            cmd += "\n"
        self.sock.sendall(cmd.encode("utf-8"))

    def _send_with_response(self, cmd: str, wait_time: float = 0.1) -> str:
        """
        Send a URScript command and read a short string response.
        This is only used for reading current joint positions.
        """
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

    # ------------------------------------------------------------------
    # Joint reading
    # ------------------------------------------------------------------
    def get_current_joints_rad(self) -> Optional[List[float]]:
        """
        Read current joint positions in radians via URScript.
        Returns None on failure.
        """
        if not self.connected or not self.sock:
            return None

        # Use a very simple get_actual_joint_positions expression
        cmd = "get_actual_joint_positions()"
        try:
            text = self._send_with_response(cmd)
        except Exception as e:
            print(f"[MoveJSocketController] Error reading joints: {e}")
            return None

        # Expect a list-like representation: [q1, q2, ..., q6]
        import re

        match = re.search(r"\[([-\d.,\s]+)\]", text)
        if not match:
            print(f"[MoveJSocketController] Could not parse joint response: {text!r}")
            return None
        try:
            values = [float(x.strip()) for x in match.group(1).split(",")]
        except ValueError as e:
            print(f"[MoveJSocketController] Failed to convert joints: {e}")
            return None

        if len(values) != 6:
            print(
                f"[MoveJSocketController] Unexpected number of joints "
                f"({len(values)} instead of 6) in response: {text!r}"
            )
            return None

        return values

    # ------------------------------------------------------------------
    # MoveJ
    # ------------------------------------------------------------------
    def build_movej_command(
        self,
        q_rad: List[float],
        a: float,
        v: float,
        t: float = 0.0,
        r: float = 0.0,
    ) -> str:
        """Build a URScript movej command string for a joint configuration."""
        if len(q_rad) != 6:
            raise ValueError("q_rad must have 6 elements")
        q_str = ", ".join(f"{q:.6f}" for q in q_rad)
        cmd = (
            "movej(["
            f"{q_str}], "
            f"a={a:.3f}, v={v:.3f}, t={t:.3f}, r={r:.3f})\n"
        )
        return cmd

    def movej(
        self,
        q_rad: List[float],
        a: Optional[float] = None,
        v: Optional[float] = None,
        r: float = 0.0,
        wait_time: float = 5.0,
    ) -> bool:
        """
        Send a single movej command and wait a fixed time.

        Args:
            q_rad: Joint angles in radians (length 6).
            a: Joint acceleration (rad/s^2), default from config.
            v: Joint speed (rad/s), default from config.
            r: Blend radius (m), usually 0 for discrete waypoints.
            wait_time: Rough wait time in seconds for the motion to finish.
        """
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

    def execute_joint_path(
        self,
        path: List[JointWaypoint],
        a: Optional[float] = None,
        v: Optional[float] = None,
        segment_wait: float = 5.0,
    ) -> bool:
        """
        Execute a sequence of JointWaypoint using movej for each waypoint.

        This is intentionally simple and conservative: each segment is executed
        sequentially with a fixed wait time.
        """
        if not path:
            print("[MoveJSocketController] Empty path, nothing to execute")
            return False
        if not self.connected or not self.sock:
            print("[MoveJSocketController] Not connected")
            return False

        a = a if a is not None else ROBOT_CONFIG.default_joint_acc_rad_s2
        v = v if v is not None else ROBOT_CONFIG.default_joint_vel_rad_s

        print(
            f"[MoveJSocketController] Executing path with {len(path)} waypoints "
            f"(a={a:.3f} rad/s², v={v:.3f} rad/s)"
        )
        for idx, wp in enumerate(path):
            label = wp.name or f"waypoint_{idx}"
            print(f"  -> Moving to {label} (index {idx})")
            success = self.movej(q_rad=wp.q_rad, a=a, v=v, r=0.0, wait_time=segment_wait)
            if not success:
                print(f"[MoveJSocketController] ✗ Failed at waypoint {idx} ({label})")
                return False

        print("[MoveJSocketController] ✓ Path execution finished")
        return True



