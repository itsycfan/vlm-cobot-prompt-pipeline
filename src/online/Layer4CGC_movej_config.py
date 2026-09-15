"""
Layer 4 CGC - MoveJ Configuration Module

This module centralizes all configuration related to MoveJ-based motion:
- Robot IP / ports
- Default joint-space motion parameters (acceleration, velocity)
- Joint limits (position and speed)
- Named key joint positions (e.g. prepare position, key task points)
"""

from dataclasses import dataclass
from typing import Dict, List


@dataclass
class JointLimits:
    """Per-joint limits in degrees and maximum joint speed in deg/s."""

    min_deg: float
    max_deg: float
    max_speed_deg_s: float


@dataclass
class RobotConfig:
    """Global robot configuration for MoveJ-based control."""

    ip: str
    command_port: int

    # Default joint motion parameters (rad/s^2 and rad/s)
    default_joint_acc_rad_s2: float
    default_joint_vel_rad_s: float

    # Joint limits for 6 joints (Base, Shoulder, Elbow, Wrist1, Wrist2, Wrist3)
    joint_limits: List[JointLimits]

    # Named key joint positions (degrees)
    # Each entry: name -> [q1_deg, q2_deg, q3_deg, q4_deg, q5_deg, q6_deg]
    named_positions_deg: Dict[str, List[float]]

    # Name of the "prepare" / wait position
    prepare_position_name: str


ROBOT_CONFIG = RobotConfig(
    ip="10.10.220.251",
    command_port=30002,
    # Conservative defaults; can be adjusted if needed
    default_joint_acc_rad_s2=0.5,
    default_joint_vel_rad_s=0.2,
    # From the UR teach pendant screenshot (Normal Mode):
    # All joints range: -363° to 363°
    # Max speed: Base/Shoulder 131 °/s, others 191 °/s
    joint_limits=[
        JointLimits(min_deg=-363.0, max_deg=363.0, max_speed_deg_s=131.0),  # Base
        JointLimits(min_deg=-363.0, max_deg=363.0, max_speed_deg_s=131.0),  # Shoulder
        JointLimits(min_deg=-363.0, max_deg=363.0, max_speed_deg_s=191.0),  # Elbow
        JointLimits(min_deg=-363.0, max_deg=363.0, max_speed_deg_s=191.0),  # Wrist 1
        JointLimits(min_deg=-363.0, max_deg=363.0, max_speed_deg_s=191.0),  # Wrist 2
        JointLimits(min_deg=-363.0, max_deg=363.0, max_speed_deg_s=191.0),  # Wrist 3
    ],
    named_positions_deg={
        # Prepare / wait position (joint-space)
        "prepare": [-32.03, -109.59, -105.20, -55.14, -90.18, -56.26],
        # Key task points (provided by the user)
        "point_A_long_bolt": [-10.19, -141.86, -32.15, -95.95, -90.20, -78.12],
        "point_B_fan": [-13.11, -138.45, -36.11, -95.39, -90.20, -75.21],
        "point_C_orange": [-21.17, -88.22, -108.61, -73.10, -90.16, -67.15],
        "point_D_fan_box": [-11.63, -139.92, -34.22, -95.82, -90.20, -76.70],
    },
    prepare_position_name="prepare",
)


