"""
Layer 4 CGC - UR10 MoveJ Control (Simplified Layer 4)

This is the new, simplified entry point for Layer4CGC:
- All motion is done via MoveJ in joint space.
- The planner operates on a small sequence of joint waypoints:
    current_joints -> prepare_joints -> target_joints
- Safety checks are performed in joint space using joint limits
  configured on the robot.
"""

import sys
import os
from pathlib import Path
from datetime import datetime
from typing import Optional
import json

# Ensure local imports work when run as a script
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from Layer4CGC_movej_config import ROBOT_CONFIG
from Layer4CGC_movej_planner import MoveJPlanner, PathValidationResult, deg_to_rad_list, rad_to_deg_list
from Layer4CGC_movej_controller import MoveJSocketController


class UR10MoveJSystem:
    """Minimal MoveJ-based control system for UR10."""

    def __init__(self):
        self.config = ROBOT_CONFIG
        self.planner = MoveJPlanner()
        self.controller = MoveJSocketController(self.config.ip, self.config.command_port)
        # Base directory for logging / visualization
        base = Path(__file__).parent / "data" / "Layer4CGC" / "path_planning_logs"
        base.mkdir(parents=True, exist_ok=True)
        self.base_log_dir = base
        self.session_dir: Optional[Path] = None
        self.session_timestamp: Optional[str] = None
        self._log_lines = []
        # Simulation flag: if True, no real robot connection or motion
        self.simulation_mode: bool = False

    # ------------------------------------------------------------------
    # Result artifact helpers for academic reporting
    # ------------------------------------------------------------------
    def _save_step1_results(self):
        """
        Save Step 1 artifacts:
        - Robot configuration snapshot (JSON)
        - Joint limits and max speed overview plot (if matplotlib is available)
        """
        if self.session_dir is None:
            return

        snapshot_path = self.session_dir / "step1_result_robot_config_snapshot.json"
        try:
            joint_limits_data = []
            for idx, jl in enumerate(self.config.joint_limits):
                joint_limits_data.append(
                    {
                        "joint_index": idx + 1,
                        "min_deg": jl.min_deg,
                        "max_deg": jl.max_deg,
                        "max_speed_deg_s": jl.max_speed_deg_s,
                    }
                )

            data = {
                "ip": self.config.ip,
                "command_port": self.config.command_port,
                "default_joint_acc_rad_s2": self.config.default_joint_acc_rad_s2,
                "default_joint_vel_rad_s": self.config.default_joint_vel_rad_s,
                "joint_limits": joint_limits_data,
                "named_positions_deg": self.config.named_positions_deg,
                "prepare_position_name": self.config.prepare_position_name,
            }
            with open(snapshot_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            self._log(f"Saved Step 1 config snapshot to {snapshot_path}")
        except Exception as e:
            self._log(f"✗ Failed to save Step 1 config snapshot: {e}")

        # Optional joint limits overview plot
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            self._log("matplotlib not available; skipping Step 1 joint limits overview plot.")
            return

        try:
            joints = list(range(1, len(self.config.joint_limits) + 1))
            mins = [jl.min_deg for jl in self.config.joint_limits]
            maxs = [jl.max_deg for jl in self.config.joint_limits]
            max_speeds = [jl.max_speed_deg_s for jl in self.config.joint_limits]

            fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

            # Joint angle limits
            ax0 = axes[0]
            for j, mn, mx in zip(joints, mins, maxs):
                ax0.plot([j, j], [mn, mx], color="tab:blue")
                ax0.scatter([j, j], [mn, mx], color="tab:blue", s=20)
            ax0.set_ylabel("Joint angle limits (deg)")
            ax0.grid(True, alpha=0.3)

            # Joint max speeds
            ax1 = axes[1]
            ax1.bar(joints, max_speeds, color="tab:orange")
            ax1.set_xlabel("Joint index")
            ax1.set_ylabel("Max joint speed (deg/s)")
            ax1.grid(True, alpha=0.3)

            fig.suptitle("UR10 joint limits and maximum speeds (configuration overview)")
            fig.tight_layout()
            out_path = self.session_dir / "step1_result_joint_limits_overview.png"
            fig.savefig(out_path, dpi=200)
            plt.close(fig)
            self._log(f"Saved Step 1 joint limits overview plot to {out_path}")
        except Exception as e:
            self._log(f"✗ Failed to save Step 1 joint limits overview plot: {e}")

    def _save_step2_results(self, current_joints_deg):
        """
        Save Step 2 artifacts:
        - Current joint configuration in degrees and radians (JSON)
        - Current pose vs joint limits visualization (if matplotlib is available)
        """
        if self.session_dir is None:
            return

        from Layer4CGC_movej_planner import deg_to_rad_list as _deg_to_rad

        snapshot_path = self.session_dir / "step2_result_current_pose_degrees_and_radians.json"
        try:
            current_joints_rad = _deg_to_rad(current_joints_deg)
            data = {
                "current_joints_deg": current_joints_deg,
                "current_joints_rad": current_joints_rad,
            }
            with open(snapshot_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            self._log(f"Saved Step 2 current pose snapshot to {snapshot_path}")
        except Exception as e:
            self._log(f"✗ Failed to save Step 2 current pose snapshot: {e}")

        try:
            import matplotlib.pyplot as plt
        except ImportError:
            self._log("matplotlib not available; skipping Step 2 current pose plot.")
            return

        try:
            joints = list(range(1, len(self.config.joint_limits) + 1))
            mins = [jl.min_deg for jl in self.config.joint_limits]
            maxs = [jl.max_deg for jl in self.config.joint_limits]

            fig, ax = plt.subplots(figsize=(10, 6))
            # Plot limits as vertical lines
            for j, mn, mx in zip(joints, mins, maxs):
                ax.plot([j, j], [mn, mx], color="tab:gray", alpha=0.6)
            # Plot current pose as points
            ax.scatter(joints, current_joints_deg, color="tab:red", label="current pose")

            ax.set_xlabel("Joint index")
            ax.set_ylabel("Joint angle (deg)")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="best")
            ax.set_title("Current joint pose vs configured joint limits")

            out_path = self.session_dir / "step2_result_current_pose_vs_limits.png"
            fig.tight_layout()
            fig.savefig(out_path, dpi=200)
            plt.close(fig)
            self._log(f"Saved Step 2 current pose plot to {out_path}")
        except Exception as e:
            self._log(f"✗ Failed to save Step 2 current pose plot: {e}")

    def _save_step3_results(self, current_joints_deg, target_joints_deg, target_name):
        """
        Save Step 3 artifacts:
        - Target joint configuration and metadata (JSON)
        - Current vs target pose vs limits plot (if matplotlib is available)
        """
        if self.session_dir is None:
            return

        from Layer4CGC_movej_planner import deg_to_rad_list as _deg_to_rad

        snapshot_path = self.session_dir / "step3_result_target_pose_and_metadata.json"
        try:
            data = {
                "current_joints_deg": current_joints_deg,
                "target_joints_deg": target_joints_deg,
                "current_joints_rad": _deg_to_rad(current_joints_deg),
                "target_joints_rad": _deg_to_rad(target_joints_deg),
                "target_name": target_name,
            }
            with open(snapshot_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            self._log(f"Saved Step 3 target pose snapshot to {snapshot_path}")
        except Exception as e:
            self._log(f"✗ Failed to save Step 3 target pose snapshot: {e}")

        try:
            import matplotlib.pyplot as plt
        except ImportError:
            self._log("matplotlib not available; skipping Step 3 current vs target plot.")
            return

        try:
            joints = list(range(1, len(self.config.joint_limits) + 1))
            mins = [jl.min_deg for jl in self.config.joint_limits]
            maxs = [jl.max_deg for jl in self.config.joint_limits]

            fig, ax = plt.subplots(figsize=(10, 6))
            for j, mn, mx in zip(joints, mins, maxs):
                ax.plot([j, j], [mn, mx], color="tab:gray", alpha=0.4)

            ax.scatter(joints, current_joints_deg, color="tab:blue", label="current")
            ax.scatter(joints, target_joints_deg, color="tab:green", label=f"target ({target_name})")

            ax.set_xlabel("Joint index")
            ax.set_ylabel("Joint angle (deg)")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="best")
            ax.set_title("Current vs target joint poses vs configured limits")

            out_path = self.session_dir / "step3_result_current_vs_target_vs_limits.png"
            fig.tight_layout()
            fig.savefig(out_path, dpi=200)
            plt.close(fig)
            self._log(f"Saved Step 3 current vs target plot to {out_path}")
        except Exception as e:
            self._log(f"✗ Failed to save Step 3 current vs target plot: {e}")

    def _save_step4_results_table(self, path):
        """
        Save Step 4 artifact:
        - Joint waypoint table (JSON) for the discrete configuration-space path.
        """
        if self.session_dir is None:
            return

        from Layer4CGC_movej_planner import rad_to_deg_list as _rad_to_deg

        table_path = self.session_dir / "step4_result_joint_waypoints_table.json"
        try:
            waypoints_info = []
            for i, wp in enumerate(path):
                waypoints_info.append(
                    {
                        "index": i,
                        "name": wp.name or f"waypoint_{i}",
                        "joints_deg": _rad_to_deg(wp.q_rad),
                    }
                )
            with open(table_path, "w", encoding="utf-8") as f:
                json.dump({"waypoints": waypoints_info}, f, indent=2)
            self._log(f"Saved Step 4 waypoint table to {table_path}")
        except Exception as e:
            self._log(f"✗ Failed to save Step 4 waypoint table: {e}")

    def _save_step5_time_profile_data(self, profile: dict):
        """
        Save Step 5 artifact:
        - Time profile data (time, joint angles, joint velocities) as JSON.
        """
        if self.session_dir is None:
            return

        out_path = self.session_dir / "step5_result_time_profile_data.json"
        try:
            # The profile dict is already JSON-serializable (lists of floats)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(profile, f, indent=2)
            self._log(f"Saved Step 5 time profile data to {out_path}")
        except Exception as e:
            self._log(f"✗ Failed to save Step 5 time profile data: {e}")

    def _save_step6_safety_results(self, path, validation: PathValidationResult):
        """
        Save Step 6 artifacts:
        - Safety validation report (JSON + human-readable text)
        - Optional peak joint velocity vs limits plot (if matplotlib is available)
        """
        if self.session_dir is None:
            return

        from Layer4CGC_movej_planner import rad_to_deg_list as _rad_to_deg

        json_path = self.session_dir / "step6_result_safety_validation_report.json"
        txt_path = self.session_dir / "step6_result_safety_validation_report.txt"

        try:
            report = {
                "is_safe": validation.is_safe,
                "messages": validation.messages,
            }
            with open(json_path, "w", encoding="utf-8") as f_json:
                json.dump(report, f_json, indent=2)

            lines = []
            lines.append(f"is_safe: {validation.is_safe}")
            if validation.messages:
                lines.append("messages:")
                for msg in validation.messages:
                    lines.append(f"  - {msg}")
            else:
                lines.append("messages: (none)")
            with open(txt_path, "w", encoding="utf-8") as f_txt:
                f_txt.write("\n".join(lines))

            self._log(f"Saved Step 6 safety validation report to {json_path} and {txt_path}")
        except Exception as e:
            self._log(f"✗ Failed to save Step 6 safety validation report: {e}")

        # Optional peak velocity vs limits plot
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            self._log("matplotlib not available; skipping Step 6 peak velocity plot.")
            return

        try:
            if not path or len(path) < 2:
                self._log("Not enough waypoints for Step 6 peak velocity plot.")
                return

            approx_segment_time_s = 2.0
            num_segments = len(path) - 1
            joints = list(range(1, len(self.config.joint_limits) + 1))

            # For each segment and each joint, compute v_peak
            seg_indices = []
            v_peaks = []
            v_limits = []

            for seg in range(num_segments):
                q_prev_deg = _rad_to_deg(path[seg].q_rad)
                q_curr_deg = _rad_to_deg(path[seg + 1].q_rad)
                for j, (q_prev, q_curr, limits) in enumerate(
                    zip(q_prev_deg, q_curr_deg, self.config.joint_limits)
                ):
                    delta = abs(q_curr - q_prev)
                    v_peak = 1.875 * delta / approx_segment_time_s
                    seg_indices.append(f"{seg}->{seg+1} J{j+1}")
                    v_peaks.append(v_peak)
                    v_limits.append(limits.max_speed_deg_s)

            if not v_peaks:
                self._log("No peak velocity data for Step 6 plot.")
                return

            # Plot as bar chart for the maximum peak per joint (aggregated)
            max_v_peak_per_joint = [0.0 for _ in joints]
            for seg in range(num_segments):
                q_prev_deg = _rad_to_deg(path[seg].q_rad)
                q_curr_deg = _rad_to_deg(path[seg + 1].q_rad)
                for j, (q_prev, q_curr, limits) in enumerate(
                    zip(q_prev_deg, q_curr_deg, self.config.joint_limits)
                ):
                    delta = abs(q_curr - q_prev)
                    v_peak = 1.875 * delta / approx_segment_time_s
                    if v_peak > max_v_peak_per_joint[j]:
                        max_v_peak_per_joint[j] = v_peak

            v_limit_per_joint = [jl.max_speed_deg_s for jl in self.config.joint_limits]

            fig, ax = plt.subplots(figsize=(10, 6))
            width = 0.35
            indices = range(len(joints))
            ax.bar(
                [i - width / 2 for i in indices],
                max_v_peak_per_joint,
                width=width,
                label="max estimated v_peak (deg/s)",
                color="tab:blue",
            )
            ax.bar(
                [i + width / 2 for i in indices],
                v_limit_per_joint,
                width=width,
                label="v_limit (deg/s)",
                color="tab:orange",
            )
            ax.set_xticks(list(indices))
            ax.set_xticklabels([f"J{j}" for j in joints])
            ax.set_ylabel("Joint velocity (deg/s)")
            ax.set_xlabel("Joint index")
            ax.grid(True, alpha=0.3)
            ax.legend(loc="best")
            ax.set_title("Estimated peak joint velocities vs configured limits (quintic model)")

            out_path = self.session_dir / "step6_result_peak_velocity_vs_limits.png"
            fig.tight_layout()
            fig.savefig(out_path, dpi=200)
            plt.close(fig)
            self._log(f"Saved Step 6 peak velocity plot to {out_path}")
        except Exception as e:
            self._log(f"✗ Failed to save Step 6 peak velocity plot: {e}")

    def _save_step7_command_preview(self, path):
        """
        Save Step 7 artifact:
        - URScript movej command sequence preview (text file) for all waypoints.
        This does not send any command to the robot; it only builds the strings.
        """
        if self.session_dir is None:
            return

        if not path:
            return

        preview_path = self.session_dir / "step7_result_urscript_command_sequence.txt"
        try:
            # Use the controller's build_movej_command helper with default motion params.
            lines = []
            a = self.config.default_joint_acc_rad_s2
            v = self.config.default_joint_vel_rad_s
            for idx, wp in enumerate(path):
                label = wp.name or f"waypoint_{idx}"
                cmd = self.controller.build_movej_command(
                    q_rad=wp.q_rad,
                    a=a,
                    v=v,
                    t=0.0,
                    r=0.0,
                )
                lines.append(f"# {idx}: {label}")
                lines.append(cmd.strip())
                lines.append("")

            with open(preview_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines))
            self._log(f"Saved Step 7 URScript command preview to {preview_path}")
        except Exception as e:
            self._log(f"✗ Failed to save Step 7 URScript command preview: {e}")

    # ------------------------------------------------------------------
    # Logging helpers
    # ------------------------------------------------------------------
    def _start_new_session(self):
        """Create a new timestamped session directory and reset log buffer."""
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_timestamp = ts
        self.session_dir = self.base_log_dir / ts
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self._log_lines = []

    def _log(self, msg: str):
        """Print to console and also buffer into session log."""
        print(msg)
        self._log_lines.append(msg)

    def _save_session_log(self):
        """Write buffered log lines to session_log.txt."""
        if self.session_dir is None:
            return
        log_path = self.session_dir / "session_log.txt"
        try:
            with open(log_path, "w", encoding="utf-8") as f:
                f.write("\n".join(self._log_lines))

            # Step 9 alias: academic reporting log filename
            step9_log_path = self.session_dir / "step9_result_session_log.txt"
            try:
                with open(step9_log_path, "w", encoding="utf-8") as f_step9_log:
                    f_step9_log.write("\n".join(self._log_lines))
                print(f"Saved Step 9 session log to {step9_log_path}")
            except Exception as e_inner:
                print(f"✗ Failed to save Step 9 session log: {e_inner}")
        except Exception as e:
            print(f"✗ Failed to save session log: {e}")

    # ------------------------------------------------------------------
    # Interactive helpers
    # ------------------------------------------------------------------
    def _choose_target_joints_deg(self):
        """
        Ask user to choose target joint position (degrees).

        Options:
        - Choose a named position from ROBOT_CONFIG.named_positions_deg
        - Or enter 6 joint angles manually (degrees)
        """
        named = self.config.named_positions_deg
        self._log("\n" + "=" * 60)
        self._log("Select Target Joint Position")
        self._log("=" * 60)
        self._log("Named positions:")
        names = list(named.keys())
        for idx, name in enumerate(names):
            q = named[name]
            self._log(f"  {idx+1}. {name}: {q}")
        self._log(f"  {len(names)+1}. Manual input (6 joint angles in degrees)")

        choice = input(f"\nYour choice (1-{len(names)+1}): ").strip()
        try:
            idx = int(choice) - 1
        except ValueError:
            idx = -1

        if 0 <= idx < len(names):
            name = names[idx]
            self._log(f"\n✓ Selected named position: {name}")
            return named[name], name

        # Manual input
        self._log("\nEnter 6 joint angles in DEGREES (space-separated), e.g.:")
        self._log("  -30.0 -100.0 -90.0 -60.0 -90.0 -60.0")
        while True:
            line = input("Joint angles (deg): ").strip()
            try:
                values = [float(x) for x in line.split()]
                if len(values) != 6:
                    print("Please enter exactly 6 numbers.")
                    continue
                self._log(f"\n✓ Target joints (deg): {values}")
                return values, "manual_target"
            except ValueError as e:
                self._log(f"Invalid input: {e}")

    # ------------------------------------------------------------------
    # Main interactive flow
    # ------------------------------------------------------------------
    def _ask_current_joints_deg(self):
        """
        Ask the user for the current joint configuration.

        为了避免通过 socket 解析 UR 的二进制状态，我们让用户自己确认：
        - 机械臂当前是否已经在配置好的 prepare 位姿；
        - 或者直接在这里手动输入 6 个关节角（从示教器抄即可）。
        """
        prepare_name = self.config.prepare_position_name
        prepare_deg = self.config.named_positions_deg.get(prepare_name)

        self._log("\n[Step 1] Specify current joint position")
        self._log("1. Robot is ALREADY at the configured prepare position "
                  f"'{prepare_name}': {prepare_deg}")
        self._log("2. Manually enter current joints (6 angles in degrees)")

        choice = input("Your choice (1 or 2): ").strip()
        if choice == "1" and prepare_deg is not None:
            self._log(f"\nAssuming current joints = prepare position '{prepare_name}'.")
            return prepare_deg

        self._log("\nEnter current joint angles in DEGREES (space-separated), e.g.:")
        self._log("  -30.0 -100.0 -90.0 -60.0 -90.0 -60.0")
        while True:
            line = input("Current joints (deg): ").strip()
            try:
                values = [float(x) for x in line.split()]
                if len(values) != 6:
                    print("Please enter exactly 6 numbers.")
                    continue
                self._log(f"\n✓ Current joints (deg): {values}")
                return values
            except ValueError as e:
                self._log(f"Invalid input: {e}")

    def run_interactive(self):
        """Run a single MoveJ-based session: plan -> (optional) connect -> (optional) execute."""
        self._start_new_session()

        self._log("\n" + "=" * 70)
        self._log("UR10 MoveJ Path Planning and Control (Simplified Layer 4)")
        self._log("=" * 70)

        # Step 1 artifacts: configuration snapshot and joint-limit overview
        self._save_step1_results()

        # ------------------------------------------------------------------
        # Mode selection: Simulation vs Real robot
        # ------------------------------------------------------------------
        self._log("\nSelect execution mode:")
        self._log("  1. Simulation mode (NO real robot connection, no motion)")
        self._log("  2. Real robot mode (connect to UR10 and execute path)")
        mode_choice = input("Mode (1/2, default=1: simulation): ").strip()
        if mode_choice == "2":
            self.simulation_mode = False
        else:
            self.simulation_mode = True
        self._log(f"\nRunning in {'SIMULATION' if self.simulation_mode else 'REAL ROBOT'} mode.")

        # Step 0: (Optional) Connect to robot
        if self.simulation_mode:
            self._log("\n[Step 0] Simulation mode: skipping robot connection.")
        else:
            self._log("\n[Step 0] Connect to robot (no motion)")
            if not self.controller.connect():
                self._log("✗ Failed to connect to robot. Exiting.")
                self._save_session_log()
                return

        try:
            # Step 1: Get current joints from user (instead of parsing robot state)
            current_joints_deg = self._ask_current_joints_deg()
            current_joints_rad = deg_to_rad_list(current_joints_deg)

            # Step 2 artifacts: current joint pose snapshot and plot
            self._save_step2_results(current_joints_deg)

            # Step 2: Get target joints (deg)
            self._log("\n[Step 2] Choose target joint position")
            target_joints_deg, target_name = self._choose_target_joints_deg()

            # Step 3 artifacts: target pose snapshot and current vs target vs limits plot
            self._save_step3_results(current_joints_deg, target_joints_deg, target_name)

            # Step 3: Plan simple joint path
            self._log("\n[Step 3] Planning joint-space path (current -> prepare -> target)")
            path = self.planner.plan_path(
                current_q_rad=current_joints_rad,
                target_q_deg=target_joints_deg,
                use_prepare=True,
                target_name=target_name,
            )
            self._log(f"  Planned {len(path)} waypoints:")
            from Layer4CGC_movej_planner import rad_to_deg_list as _rad_to_deg

            for i, wp in enumerate(path):
                label = wp.name or f"waypoint_{i}"
                self._log(
                    f"    {i}: {label}, joints (deg) = "
                    f"{['%.2f' % v for v in _rad_to_deg(wp.q_rad)]}"
                )

            # Step 3.5: Visualize planner-level waypoints (discrete joints per waypoint)
            self._save_waypoints_visualization(path)
            # Step 4 artifact table: discrete joint waypoint table
            self._save_step4_results_table(path)

            # Step 3.6: Build time profile and save interpolated joint angle / velocity plots
            profile = self.planner.build_time_profile(path, segment_time=2.0, dt=0.05)
            self._save_profile_visualizations(profile)

            # Step 5 artifact: time profile data (for later analysis / plotting)
            self._save_step5_time_profile_data(profile)

            # Step 4: Safety validation
            self._log("\n[Step 4] Joint-space safety check (using UR joint limits)")
            validation: PathValidationResult = self.planner.validate_path(path)
            if validation.messages:
                self._log("  Safety messages:")
                for msg in validation.messages:
                    self._log("   - " + msg)
            else:
                self._log("  No safety issues detected based on configured joint limits.")

            # Step 6 artifacts: safety validation report and peak velocity vs limits
            self._save_step6_safety_results(path, validation)

            if not validation.is_safe:
                self._log("\n✗ Path is NOT safe based on joint limits.")
                resp = input("Override and execute anyway? (yes/no): ").strip().lower()
                if resp not in ("yes", "y"):
                    self._log("Execution cancelled due to safety check.")
                    self._save_session_info(
                        current_joints_deg, target_joints_deg, target_name, path, validation
                    )
                    return
            else:
                self._log("\n✓ Path passes joint-space safety checks.")

            # Step 7 artifact: URScript command sequence preview (for all waypoints)
            self._save_step7_command_preview(path)

            # Save session info before execution / simulation (Step 9 summary artifacts)
            self._save_session_info(
                current_joints_deg, target_joints_deg, target_name, path, validation
            )

            # Step 5: Confirm and execute / simulate
            if self.simulation_mode:
                self._log("\n[Step 5] Simulation: path will NOT be sent to robot.")
                resp = input(
                    "Review only (no motion). Continue simulation? (yes/no): "
                ).strip().lower()
                if resp not in ("yes", "y"):
                    self._log("Simulation cancelled by user.")
                    return
                # In simulation we consider execution 'successful' logically.
                self._log("\n✓ Simulation complete. No commands were sent to the robot.")
            else:
                self._log("\n[Step 5] Execute MoveJ path on robot")
                resp = input("Execute path? (yes/no): ").strip().lower()
                if resp not in ("yes", "y"):
                    self._log("Execution cancelled by user.")
                    return

                ok = self.controller.execute_joint_path(path)
                if ok:
                    self._log("\n✓ MoveJ path execution finished successfully.")
                else:
                    self._log("\n✗ MoveJ path execution failed.")

        finally:
            if self.simulation_mode:
                self._log("\nSimulation mode finished (no robot to disconnect).")
            else:
                self._log("\nDisconnecting from robot...")
                self.controller.disconnect()
            self._save_session_log()

    # ------------------------------------------------------------------
    # Session info + visualization
    # ------------------------------------------------------------------
    def _save_session_info(
        self,
        current_joints_deg,
        target_joints_deg,
        target_name,
        path,
        validation: PathValidationResult,
    ):
        """Save a detailed JSON summary of this session + artifact descriptions."""
        if self.session_dir is None:
            return

        waypoints_info = []
        from Layer4CGC_movej_planner import rad_to_deg_list as _rad_to_deg

        for i, wp in enumerate(path):
            waypoints_info.append(
                {
                    "index": i,
                    "name": wp.name or f"waypoint_{i}",
                    "joints_deg": _rad_to_deg(wp.q_rad),
                }
            )
        
        # Describe generated artifacts (plots, logs, etc.)
        artifacts = [
            {
                "type": "image",
                "filename": "joint_angles_profile.png",
                "description": (
                    "Joint angles (deg) for all 6 joints plotted over time along the planned "
                    "MoveJ path. Each subplot shows J1..J6 as a function of time."
                ),
            },
            {
                "type": "image",
                "filename": "joint_velocities_profile.png",
                "description": (
                    "Approximate joint velocities (deg/s) for all 6 joints over time, "
                    "computed by finite differences on the interpolated joint angles."
                ),
            },
            {
                "type": "image",
                "filename": "joint_waypoints_planner.png",
                "description": (
                    "Discrete joint-space waypoints produced by MoveJPlanner (e.g. current, "
                    "prepare, target), showing each joint angle (deg) versus waypoint index."
                ),
            },
            {
                "type": "text",
                "filename": "session_log.txt",
                "description": (
                    "Step-by-step console log for this session, including mode selection, "
                    "user inputs, planning details, safety check messages and execution outcome."
                ),
            },
        ]

        data = {
            "session_timestamp": self.session_timestamp,
            "robot_ip": self.config.ip,
            "mode": "simulation" if getattr(self, "simulation_mode", False) else "real",
            "current_joints_deg": current_joints_deg,
            "target_joints_deg": target_joints_deg,
            "target_name": target_name,
            "waypoints": waypoints_info,
            "validation": {
                "is_safe": validation.is_safe,
                "messages": validation.messages,
            },
            "motion_params": {
                "default_joint_acc_rad_s2": self.config.default_joint_acc_rad_s2,
                "default_joint_vel_rad_s": self.config.default_joint_vel_rad_s,
            },
            "artifacts": artifacts,
        }

        json_path = self.session_dir / "session_info.json"
        summary_path = self.session_dir / "summary_report.txt"
        try:
            # Save structured JSON
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            self._log(f"Saved session info to {json_path}")

            # Step 9 alias: academic reporting friendly filename
            step9_json_path = self.session_dir / "step9_result_session_summary.json"
            try:
                with open(step9_json_path, "w", encoding="utf-8") as f_step9:
                    json.dump(data, f_step9, indent=2)
                self._log(f"Saved Step 9 session summary JSON to {step9_json_path}")
            except Exception as e_inner:
                self._log(f"✗ Failed to save Step 9 session summary JSON: {e_inner}")

            # Save a human-readable text summary including artifact descriptions
            lines = []
            lines.append(f"Session timestamp: {self.session_timestamp}")
            lines.append(f"Robot IP: {self.config.ip}")
            lines.append(f"Mode: {'simulation' if getattr(self, 'simulation_mode', False) else 'real'}")
            lines.append("")
            lines.append("Current joints (deg):")
            lines.append(f"  {current_joints_deg}")
            lines.append("Target joints (deg):")
            lines.append(f"  {target_joints_deg}  (target name: {target_name})")
            lines.append("")
            lines.append(f"Number of waypoints (including current/prepare/target): {len(waypoints_info)}")
            lines.append("")
            lines.append("Validation summary:")
            lines.append(f"  is_safe: {validation.is_safe}")
            if validation.messages:
                lines.append("  messages:")
                for msg in validation.messages:
                    lines.append(f"    - {msg}")
            else:
                lines.append("  messages: (none)")
            lines.append("")
            lines.append("Generated artifacts:")
            for art in artifacts:
                lines.append(f"  - {art['filename']} ({art['type']}): {art['description']}")
            lines.append("")

            with open(summary_path, "w", encoding="utf-8") as f_txt:
                f_txt.write("\n".join(lines))
            self._log(f"Saved human-readable summary to {summary_path}")

            # Step 9 alias: human-readable summary for academic reporting
            step9_txt_path = self.session_dir / "step9_result_session_summary_human_readable.txt"
            try:
                with open(step9_txt_path, "w", encoding="utf-8") as f_step9_txt:
                    f_step9_txt.write("\n".join(lines))
                self._log(f"Saved Step 9 human-readable summary to {step9_txt_path}")
            except Exception as e_inner:
                self._log(f"✗ Failed to save Step 9 human-readable summary: {e_inner}")

        except Exception as e:
            self._log(f"✗ Failed to save session info or summary: {e}")

    def _save_waypoints_visualization(self, path):
        """
        Visualize the discrete waypoints produced by MoveJPlanner.

        Each subplot shows one joint (deg) as a function of waypoint index.
        This highlights the high-level plan: current -> prepare -> target.
        """
        if self.session_dir is None:
            return

        if not path:
            self._log("No waypoints; skipping planner waypoint visualization.")
            return

        try:
            import matplotlib.pyplot as plt
        except ImportError:
            self._log("matplotlib not available; skipping planner waypoint visualization.")
            return

        from Layer4CGC_movej_planner import rad_to_deg_list as _rad_to_deg

        num_wps = len(path)
        indices = list(range(num_wps))
        # Convert each waypoint to degrees
        q_deg_per_wp = [_rad_to_deg(wp.q_rad) for wp in path]
        # Re-arrange to per-joint lists
        joints_deg = [[q[j] for q in q_deg_per_wp] for j in range(6)]
        labels = [wp.name or f"wp_{i}" for i, wp in enumerate(path)]

        # Single plot: all 6 joints over waypoint index
        fig, ax = plt.subplots(figsize=(10, 6))
        for j in range(6):
            ax.plot(indices, joints_deg[j], marker="o", label=f"J{j+1}")
        ax.set_xlabel("Waypoint index")
        ax.set_ylabel("Joint angle (deg)")
        ax.set_xticks(indices)
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best")

        fig.suptitle("MoveJPlanner Waypoints (joint angles per waypoint)")
        fig.tight_layout()
        out_path = self.session_dir / "joint_waypoints_planner.png"
        fig.savefig(out_path, dpi=200)
        plt.close(fig)
        self._log(f"Saved planner waypoint visualization to {out_path}")

    def _save_profile_visualizations(self, profile: dict):
        """Generate and save joint angle / speed plots based on time profile."""
        if self.session_dir is None:
            return

        try:
            import matplotlib.pyplot as plt
        except ImportError:
            self._log("matplotlib not available; skipping visualizations.")
            return
        
        t = profile.get("time", [])
        joints = profile.get("joints_deg", [])
        vels = profile.get("joint_vel_deg_s", [])

        if not t or len(joints) != 6:
            self._log("Profile data incomplete; skipping visualizations.")
            return
        
        # Angles vs time (all 6 joints overlaid in one plot)
        fig1, ax1 = plt.subplots(figsize=(10, 6))
        for j in range(6):
            ax1.plot(t, joints[j], label=f"J{j+1}")
        ax1.set_xlabel("Time (s)")
        ax1.set_ylabel("Joint angle (deg)")
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="best")
        fig1.suptitle("Joint Angles vs Time (MoveJ path)")
        fig1.tight_layout()
        angle_path = self.session_dir / "joint_angles_profile.png"
        fig1.savefig(angle_path, dpi=200)
        plt.close(fig1)
        self._log(f"Saved joint angle profile to {angle_path}")

        # Velocities vs time (all 6 joints overlaid in one plot)
        if vels and len(vels) == 6:
            fig2, ax2 = plt.subplots(figsize=(10, 6))
            for j in range(6):
                ax2.plot(t, vels[j], label=f"dJ{j+1}/dt")
            ax2.set_xlabel("Time (s)")
            ax2.set_ylabel("Joint velocity (deg/s)")
            ax2.grid(True, alpha=0.3)
            ax2.legend(loc="best")
            fig2.suptitle("Joint Velocities vs Time (MoveJ path)")
            fig2.tight_layout()
            vel_path = self.session_dir / "joint_velocities_profile.png"
            fig2.savefig(vel_path, dpi=200)
            plt.close(fig2)
            self._log(f"Saved joint velocity profile to {vel_path}")


def main():
    """Main entry point for the simplified MoveJ Layer4CGC."""
    system = UR10MoveJSystem()
    try:
        system.run_interactive()
    except KeyboardInterrupt:
        print("\n\nProgram interrupted by user")


if __name__ == "__main__":
    main()


