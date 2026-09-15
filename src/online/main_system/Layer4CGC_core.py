"""
Layer 4 CGC - UR10 MoveJ Control: Connect robot, plan path (initial->prepare->target), validate safety, execute with real-time monitoring.
"""

import sys
import os
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any, List
import json
import time
import math
import threading

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from Layer4CGC_movej_planner import (
    ROBOT_CONFIG, MoveJPlanner, PathValidationResult,
    deg_to_rad_list, rad_to_deg_list, MoveJSocketController, JointWaypoint
)
from Layer4CGC_ur_state_reader import URStateReader
from infra_config import get_config


class UR10MoveJSystem:
    """UR10 MoveJ control system with path planning and execution monitoring."""

    def __init__(self):
        config = get_config()
        self.config = ROBOT_CONFIG
        self.config.ip = config.get("robot.ip_address", ROBOT_CONFIG.ip)
        self.config.command_port = config.get("robot.port", ROBOT_CONFIG.command_port)
        
        self.planner = MoveJPlanner()
        self.controller = MoveJSocketController(self.config.ip, self.config.command_port)
        self.state_reader = URStateReader(self.config.ip, state_port=30003)
        
        project_root = Path(__file__).resolve().parent.parent.parent
        self.base_log_dir = project_root / "data" / "Layer4CGC" / "path_planning_logs"
        self.base_log_dir.mkdir(parents=True, exist_ok=True)
        self.session_dir: Optional[Path] = None
        self.session_timestamp: Optional[str] = None
        self._log_lines = []

    def _start_new_session(self):
        """Create timestamped session directory."""
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_timestamp = ts
        self.session_dir = self.base_log_dir / ts
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self._log_lines = []

    def _log(self, msg: str):
        """Print and buffer log message."""
        print(msg)
        self._log_lines.append(msg)

    def _save_session_log(self):
        """Save buffered log to file."""
        if self.session_dir is None:
            return
        try:
            with open(self.session_dir / "session_log.txt", "w", encoding="utf-8") as f:
                f.write("\n".join(self._log_lines))
        except Exception as e:
            print(f"✗ Failed to save session log: {e}")

    def tcp_pose_to_joint_angles(self, x_mm: float, y_mm: float, z_mm: float,
                                  rx: float, ry: float, rz: float,
                                  q_near: Optional[List[float]] = None) -> Optional[List[float]]:
        """Convert TCP pose to joint angles using movel (moves robot temporarily)."""
        if not self.controller.connected:
            self._log("✗ Controller not connected")
            return None
        
        try:
            x_m, y_m, z_m = x_mm / 1000.0, y_mm / 1000.0, z_mm / 1000.0
            self._log("  ⚠ Moving robot to target pose to obtain joint angles...")
            
            current_joints_deg = None
            if self.state_reader.connected:
                current_joints_deg = self.state_reader.get_current_joints_deg(max_attempts=3)
            
            movel_cmd = f"movel(p[{x_m:.6f}, {y_m:.6f}, {z_m:.6f}, {rx:.6f}, {ry:.6f}, {rz:.6f}], a=0.1, v=0.05, r=0.0)\n"
            self.controller._send_raw(movel_cmd)
            time.sleep(4.0)
            
            target_joints_rad = None
            if self.state_reader.connected:
                for attempt in range(5):
                    state = self.state_reader.read_state(method='v3', velocity_offset=312)
                    if state and 'joints_rad' in state:
                        joints_rad = state['joints_rad']
                        if len(joints_rad) == 6:
                            joints_deg = [math.degrees(j) for j in joints_rad]
                            if all(-200.0 <= j <= 200.0 for j in joints_deg):
                                target_joints_rad = joints_rad
                                self._log(f"✓ Obtained joint angles: {[f'{j:.2f}' for j in joints_deg]} deg")
                                break
                    time.sleep(0.2)
            
            if current_joints_deg and target_joints_rad:
                initial_deg = self.config.named_positions_deg.get("Initial")
                if initial_deg:
                    is_at_initial = all(abs(c - i) < 1.0 for c, i in zip(current_joints_deg, initial_deg))
                    if not is_at_initial:
                        self._log("  Moving back to initial position...")
                        self.controller.movej(
                            q_rad=deg_to_rad_list(initial_deg),
                            a=self.config.default_joint_acc_rad_s2,
                            v=self.config.default_joint_vel_rad_s,
                            wait_time=5.0
                        )
                        time.sleep(1.0)
            
            return target_joints_rad if target_joints_rad else None
                
        except Exception as e:
            self._log(f"✗ Error solving inverse kinematics: {e}")
            import traceback
            traceback.print_exc()
            return None

    def get_layer3sva_target(self, test_mode: bool = False, test_point_name: str = "point_B_fan") -> Optional[Dict[str, Any]]:
        """Get target coordinates from Layer3SVA workflow or test mode."""
        if test_mode:
            try:
                project_root = Path(__file__).resolve().parent.parent.parent
                key_points_file = project_root / "data" / "Layer3SVA" / "key_points_records.json"
                
                if not key_points_file.exists():
                    self._log(f"✗ Test mode: key_points_records.json not found")
                    return None
                
                with open(key_points_file, 'r', encoding='utf-8') as f:
                    key_points = json.load(f)
                
                test_record = next((r for r in key_points if r.get('point_name') == test_point_name), None)
                if not test_record:
                    self._log(f"✗ Test mode: Point '{test_point_name}' not found")
                    return None
                
                tcp_coords = test_record.get('tcp_coordinates', {})
                if not tcp_coords:
                    self._log(f"✗ Test mode: No TCP coordinates found")
                    return None
                
                joints_dict = test_record.get('joint_coordinates_movej_deg', {})
                joints_deg = None
                if joints_dict:
                    joints_deg = [joints_dict.get(f'q{i+1}', 0.0) for i in range(6)]
                
                result = {
                    'x_3d': tcp_coords.get('x', 0.0),
                    'y_3d': tcp_coords.get('y', 0.0),
                    'z_3d': tcp_coords.get('z', 0.0),
                    'rx': tcp_coords.get('rx', 0.0),
                    'ry': tcp_coords.get('ry', 0.0),
                    'rz': tcp_coords.get('rz', 0.0),
                    'joints_deg': joints_deg,
                }
                
                self._log(f"✓ Test mode: Using point '{test_point_name}'")
                self._log(f"  Position: ({result['x_3d']:.2f}, {result['y_3d']:.2f}, {result['z_3d']:.2f}) mm")
                if result['joints_deg']:
                    self._log(f"  Joint angles (deg): {result['joints_deg']}")
                
                return result
                
            except Exception as e:
                self._log(f"✗ Test mode error: {e}")
                import traceback
                traceback.print_exc()
                return None
        
        # Normal mode: get from Layer3SVA workflow
        try:
            from Layer3SVA_core import Layer3SVACore
            
            self._log("\n[Step] Getting target coordinates from Layer3SVA...")
            layer3_core = Layer3SVACore()
            results = layer3_core.process_complete_workflow(task_data=None)
            
            if not results or not results.get('coordinates_3d'):
                self._log("✗ No coordinates found in Layer3SVA results")
                return None
            
            target_coord = results['coordinates_3d'][0]
            result = {
                'x_3d': target_coord.get('x_3d', 0.0),
                'y_3d': target_coord.get('y_3d', 0.0),
                'z_3d': target_coord.get('z_3d', 0.0),
                'rx': target_coord.get('rx', 0.0),
                'ry': target_coord.get('ry', 0.0),
                'rz': target_coord.get('rz', 0.0),
                'joints_deg': None,
            }
            
            point_name = target_coord.get('point_name', '')
            if point_name:
                try:
                    key_points_file = layer3_core.key_points_records_file
                    if key_points_file.exists():
                        with open(key_points_file, 'r', encoding='utf-8') as f:
                            key_points = json.load(f)
                        for record in key_points:
                            if record.get('point_name') == point_name:
                                joints_dict = record.get('joint_coordinates_movej_deg', {})
                                if joints_dict:
                                    result['joints_deg'] = [joints_dict.get(f'q{i+1}', 0.0) for i in range(6)]
                                    self._log(f"✓ Found joint angles for point '{point_name}'")
                                break
                except Exception as e:
                    self._log(f"  Note: Could not load joint angles: {e}")
            
            self._log(f"✓ Target coordinates from Layer3SVA")
            return result
            
        except ImportError:
            self._log("✗ Failed to import Layer3SVACore")
            return None
        except Exception as e:
            self._log(f"✗ Error getting Layer3SVA target: {e}")
            import traceback
            traceback.print_exc()
            return None

    def run_simplified_workflow(self):
        """Main workflow: connect -> check position -> plan -> validate -> execute."""
        self._start_new_session()
        self._log("\n" + "=" * 70)
        self._log("UR10 MoveJ Simplified Workflow")
        self._log("=" * 70)
        
        try:
            # Step 1: Connect to robot
            self._log("\n[Step 1] Connecting to robot...")
            if not self.state_reader.connect(timeout=3.0):
                self._log("  ⚠ Warning: Failed to connect to state port")
            else:
                self._log("  ✓ Connected to state port")
            
            if not self.controller.connect():
                self._log("✗ Failed to connect to command port. Exiting.")
                self.state_reader.disconnect()
                self._save_session_log()
                return
            self._log("  ✓ Connected to command port")
            
            # Step 2: Read current position and move to initial if needed
            self._log("\n[Step 2] Reading current position...")
            current_joints_deg = None
            if self.state_reader.connected:
                current_joints_deg = self.state_reader.get_current_joints_deg(max_attempts=5)
            
            if not current_joints_deg or len(current_joints_deg) != 6:
                initial_deg = self.config.named_positions_deg.get("Initial")
                if initial_deg:
                    current_joints_deg = initial_deg
                else:
                    self._log("✗ No initial position configured. Exiting.")
                    return
            else:
                self._log(f"✓ Current joints (deg): {current_joints_deg}")
            
            initial_deg = self.config.named_positions_deg.get("Initial")
            if not initial_deg:
                self._log("✗ No initial position configured. Exiting.")
                return

            is_at_initial = all(abs(c - i) < 1.0 for c, i in zip(current_joints_deg, initial_deg))
            if not is_at_initial:
                self._log("  Moving to initial point...")
                if not self.controller.movej(
                    q_rad=deg_to_rad_list(initial_deg),
                    a=self.config.default_joint_acc_rad_s2,
                    v=self.config.default_joint_vel_rad_s,
                    wait_time=10.0
                ):
                    self._log("✗ Failed to move to initial point. Exiting.")
                    return
                self._log("✓ Moved to initial point")
                time.sleep(1.0)
                if self.state_reader.connected:
                    current_joints_deg = self.state_reader.get_current_joints_deg(max_attempts=5)
            else:
                self._log("✓ Already at initial point")
            
            # Step 3: Get target and convert to joint angles
            self._log("\n[Step 3] Getting target coordinates...")
            target_tcp = self.get_layer3sva_target(test_mode=True, test_point_name="point_B_fan")
            if not target_tcp:
                self._log("✗ Failed to get target. Exiting.")
                return
            
            current_joints_rad = deg_to_rad_list(current_joints_deg)
            target_joints_deg = None
            if target_tcp.get('joints_deg'):
                target_joints_deg = target_tcp['joints_deg']
                self._log("  Using joint angles from key_points_records")
            else:
                self._log("  Converting TCP pose to joint angles...")
                target_joints_rad = self.tcp_pose_to_joint_angles(
                    target_tcp['x_3d'], target_tcp['y_3d'], target_tcp['z_3d'],
                    target_tcp['rx'], target_tcp['ry'], target_tcp['rz'],
                    q_near=current_joints_rad
                )
                if not target_joints_rad:
                    self._log("✗ Failed to convert TCP pose to joint angles. Exiting.")
                    return
                target_joints_deg = rad_to_deg_list(target_joints_rad)
            
            self._log(f"✓ Target joints (deg): {target_joints_deg}")
            
            # Step 4: Plan path
            self._log("\n[Step 4] Planning path: initial -> prepare -> target...")
            path = self.planner.plan_path(
                current_q_rad=current_joints_rad,
                target_q_deg=target_joints_deg,
                use_prepare=True,
                target_name="target_from_layer3sva",
            )
            self._log(f"  Planned {len(path)} waypoints")
            
            # Step 5: Validate path safety
            self._log("\n[Step 5] Validating path safety...")
            validation: PathValidationResult = self.planner.validate_path(path)
            if validation.messages:
                for msg in validation.messages:
                    self._log(f"   - {msg}")
            else:
                self._log("  No safety issues detected.")

            if not validation.is_safe:
                self._log("\n✗ Path is NOT safe based on joint limits.")
                resp = input("Override and execute anyway? (yes/no): ").strip().lower()
                if resp not in ("yes", "y"):
                    self._log("Execution cancelled due to safety check.")
                    return
            else:
                self._log("\n✓ Path passes safety checks.")
            
            # Step 6: Execute path with monitoring
            self._log("\n[Step 6] Executing path with real-time monitoring...")
            prepare_wp = next((wp for wp in path if wp.name == "prepare"), None)
            real_data = None
            
            if prepare_wp:
                self._log("  Moving to prepare point...")
                real_data = self._execute_with_monitoring([prepare_wp], label="prepare")
                if real_data is None:
                    self._log("✗ Failed to move to prepare point")
                    return
                self._log("  Waiting 5 seconds at prepare point...")
                time.sleep(5.0)
            
            target_wp = path[-1]
            self._log("  Moving to target point...")
            target_data = self._execute_with_monitoring([target_wp], label="target")
            if target_data is None:
                self._log("✗ Failed to move to target point")
                return
            
            self._log("\n✓ Path execution completed successfully")
            
            # Step 7: Save data and generate visualizations
            self._log("\n[Step 7] Saving execution data and generating visualizations...")
            all_recorded_data = {'prepare_data': real_data, 'target_data': target_data}
            
            if real_data and len(real_data.get('time', [])) > 0:
                self._save_real_data_to_json(real_data, label="prepare")
            if target_data and len(target_data.get('time', [])) > 0:
                self._save_real_data_to_json(target_data, label="target")
            
            try:
                profile = self.planner.build_time_profile(path, segment_time=2.0, dt=0.05)
                self._save_time_profile_data(profile)
                self._save_profile_visualizations(profile, path, suffix="_predicted")
            except Exception as e:
                self._log(f"  ⚠ Warning: Could not generate predicted profile: {e}")
            
            if target_data and len(target_data.get('time', [])) > 0:
                self._save_comprehensive_real_data_visualizations(target_data, path)
            
            self._save_path_planning_results(path, validation, current_joints_deg, target_joints_deg)
            self._save_detailed_safety_report(path, validation)
            self._save_session_summary(current_joints_deg, target_joints_deg, path, validation, all_recorded_data)
            self._log("✓ All data and visualizations saved")
            
        except KeyboardInterrupt:
            self._log("\n\nProgram interrupted by user")
        except Exception as e:
            self._log(f"\n✗ Error during workflow: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self._log("\nDisconnecting from robot...")
            self.controller.disconnect()
            self.state_reader.disconnect()
            self._save_session_log()

    def _execute_with_monitoring(self, waypoints: List[JointWaypoint], label: str = "waypoint") -> Optional[Dict[str, Any]]:
        """Execute waypoints with real-time monitoring (passive read-only)."""
        if not waypoints:
            return None
        
        if not self.state_reader.connected:
            self._log("⚠ State reader not connected; cannot monitor execution.")
            for wp in waypoints:
                if not self.controller.movej(wp.q_rad, self.config.default_joint_acc_rad_s2, 
                                            self.config.default_joint_vel_rad_s, wait_time=5.0):
                    return None
            return {}
        
        recorded_data = {
            'time': [], 'joints_deg': [], 'joint_velocities_deg_s': [],
            'joint_currents': [], 'tcp_pose': [], 'tcp_speed': [], 'timestamps': []
        }
        
        start_time = time.time()
        recording_active = threading.Event()
        recording_active.set()
        
        def record_loop():
            """Background thread for passive state monitoring."""
            last_sample_time = start_time
            sample_count = 0
            failed_reads = 0
            
            while recording_active.is_set():
                current_time = time.time()
                if current_time - last_sample_time >= 0.05:
                    try:
                        state = self.state_reader.read_state(method='v3', velocity_offset=312, timeout=0.2)
                        if state:
                            relative_time = current_time - start_time
                            recorded_data['time'].append(relative_time)
                            sample_count += 1
                            
                            if 'joints_deg' in state:
                                recorded_data['joints_deg'].append(state['joints_deg'])
                            if 'joint_velocities_deg_s' in state:
                                recorded_data['joint_velocities_deg_s'].append(state['joint_velocities_deg_s'])
                            elif 'joint_velocities_rad_s' in state:
                                recorded_data['joint_velocities_deg_s'].append([math.degrees(v) for v in state['joint_velocities_rad_s']])
                            if 'joint_currents' in state:
                                recorded_data['joint_currents'].append(state['joint_currents'])
                            if 'tcp_pose' in state:
                                tcp = state['tcp_pose']
                                if isinstance(tcp, dict):
                                    recorded_data['tcp_pose'].append([tcp.get('x', 0.0), tcp.get('y', 0.0), tcp.get('z', 0.0),
                                                                      tcp.get('rx', 0.0), tcp.get('ry', 0.0), tcp.get('rz', 0.0)])
                                else:
                                    recorded_data['tcp_pose'].append(tcp)
                            if 'tcp_speed' in state:
                                recorded_data['tcp_speed'].append(state['tcp_speed'])
                            if 'timestamp' in state:
                                recorded_data['timestamps'].append(state['timestamp'])
                        else:
                            failed_reads += 1
                    except Exception:
                        failed_reads += 1
                    
                    last_sample_time = current_time
                time.sleep(0.01)
            
            if sample_count == 0 and failed_reads > 0:
                self._log(f"    ⚠ Recording thread: {failed_reads} failed reads, 0 successful")
        
        record_thread = threading.Thread(target=record_loop, daemon=True)
        record_thread.start()
        time.sleep(0.1)
        
        for idx, wp in enumerate(waypoints):
            wp_label = wp.name or f"{label}_{idx}"
            self._log(f"    -> Executing {wp_label}...")
            if not self.controller.movej(wp.q_rad, self.config.default_joint_acc_rad_s2,
                                        self.config.default_joint_vel_rad_s, wait_time=5.0):
                self._log(f"✗ Failed to execute {wp_label}")
                recording_active.clear()
                return None
            time.sleep(1.0)
        
        recording_active.clear()
        time.sleep(0.2)
        record_thread.join(timeout=2.0)
        
        num_samples = len(recorded_data['time'])
        self._log(f"    ✓ Recorded {num_samples} data samples")
        
        if num_samples == 0:
            self._log("    ⚠ Warning: No data samples recorded.")
        
        # Reorganize data for plotting
        if len(recorded_data['joints_deg']) > 0 and isinstance(recorded_data['joints_deg'][0], list):
            recorded_data['joints_deg_per_joint'] = [[sample[j] for sample in recorded_data['joints_deg']] for j in range(6)]
        if len(recorded_data.get('joint_velocities_deg_s', [])) > 0 and isinstance(recorded_data['joint_velocities_deg_s'][0], list):
            recorded_data['joint_velocities_deg_s_per_joint'] = [[sample[j] for sample in recorded_data['joint_velocities_deg_s']] for j in range(6)]
        if len(recorded_data.get('joint_currents', [])) > 0 and isinstance(recorded_data['joint_currents'][0], list):
            recorded_data['joint_currents_per_joint'] = [[sample[j] for sample in recorded_data['joint_currents']] for j in range(6)]
        
        return recorded_data

    def _save_real_data_to_json(self, real_data: dict, label: str = "execution"):
        """Save real execution data to JSON."""
        if self.session_dir is None:
            return
        try:
            json_data = {
                'time': real_data.get('time', []),
                'joints_deg': real_data.get('joints_deg', []),
                'joint_velocities_deg_s': real_data.get('joint_velocities_deg_s', []),
                'joint_currents': real_data.get('joint_currents', []),
                'tcp_pose': real_data.get('tcp_pose', []),
                'tcp_speed': real_data.get('tcp_speed', []),
                'timestamps': real_data.get('timestamps', []),
                'metadata': {'num_samples': len(real_data.get('time', [])), 'label': label}
            }
            with open(self.session_dir / f"real_execution_data_{label}.json", "w", encoding="utf-8") as f:
                json.dump(json_data, f, indent=2)
            self._log(f"  ✓ Saved real execution data to {label}")
        except Exception as e:
            self._log(f"  ✗ Failed to save real execution data: {e}")
    
    def _save_time_profile_data(self, profile: dict):
        """Save predicted time profile data."""
        if self.session_dir is None:
            return
        try:
            with open(self.session_dir / "predicted_time_profile.json", "w", encoding="utf-8") as f:
                json.dump(profile, f, indent=2)
            self._log(f"  ✓ Saved predicted time profile")
        except Exception as e:
            self._log(f"  ✗ Failed to save predicted time profile: {e}")
    
    def _save_path_planning_results(self, path, validation, current_joints_deg, target_joints_deg):
        """Save path planning results."""
        if self.session_dir is None:
            return
        try:
            waypoints_info = [{
                'index': i, 'name': wp.name or f"waypoint_{i}",
                'joints_deg': rad_to_deg_list(wp.q_rad), 'joints_rad': wp.q_rad
            } for i, wp in enumerate(path)]
            
            data = {
                'current_joints_deg': current_joints_deg,
                'target_joints_deg': target_joints_deg,
                'waypoints': waypoints_info,
                'validation': {'is_safe': validation.is_safe, 'messages': validation.messages},
                'motion_params': {
                    'default_joint_acc_rad_s2': self.config.default_joint_acc_rad_s2,
                    'default_joint_vel_rad_s': self.config.default_joint_vel_rad_s,
                }
            }
            with open(self.session_dir / "path_planning_results.json", "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
            self._log(f"  ✓ Saved path planning results")
        except Exception as e:
            self._log(f"  ✗ Failed to save path planning results: {e}")
    
    def _save_detailed_safety_report(self, path, validation: PathValidationResult):
        """Save detailed safety analysis report."""
        if self.session_dir is None:
            return
        
        json_path = self.session_dir / "detailed_safety_report.json"
        txt_path = self.session_dir / "detailed_safety_report.txt"
        
        try:
            report = {
                'is_safe': validation.is_safe, 'messages': validation.messages,
                'waypoint_count': len(path),
                'joint_limits': [{
                    'joint_index': i + 1, 'min_deg': jl.min_deg, 'max_deg': jl.max_deg,
                    'max_speed_deg_s': jl.max_speed_deg_s
                } for i, jl in enumerate(self.config.joint_limits)]
            }
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
            
            lines = [
                "=" * 70, "Detailed Safety Analysis Report", "=" * 70,
                f"\nSafety Status: {'✓ SAFE' if validation.is_safe else '✗ UNSAFE'}",
                f"Number of waypoints: {len(path)}",
                "\n" + "-" * 70, "Joint Limits Configuration:", "-" * 70
            ]
            lines.extend([f"  Joint {i+1}: [{jl.min_deg:.1f}°, {jl.max_deg:.1f}°], Max speed: {jl.max_speed_deg_s:.1f}°/s"
                         for i, jl in enumerate(self.config.joint_limits)])
            lines.extend(["\n" + "-" * 70, "Safety Messages:", "-" * 70])
            lines.extend([f"  - {msg}" for msg in validation.messages] if validation.messages else ["  No safety issues detected."])
            lines.extend(["\n" + "-" * 70, "Waypoint Details:", "-" * 70])
            for i, wp in enumerate(path):
                joints_deg = rad_to_deg_list(wp.q_rad)
                lines.extend([f"\n  Waypoint {i}: {wp.name or 'unnamed'}", f"    Joints (deg): {[f'{j:.2f}' for j in joints_deg]}"])
            
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines))
            self._log(f"  ✓ Saved detailed safety report")
        except Exception as e:
            self._log(f"  ✗ Failed to save detailed safety report: {e}")
    
    def _save_session_summary(self, current_joints_deg, target_joints_deg, path, validation, recorded_data):
        """Save comprehensive session summary."""
        if self.session_dir is None:
            return

        summary_path = self.session_dir / "session_summary.json"
        txt_path = self.session_dir / "session_summary.txt"
        
        try:
            summary = {
                'session_timestamp': self.session_timestamp, 'robot_ip': self.config.ip,
                'current_joints_deg': current_joints_deg, 'target_joints_deg': target_joints_deg,
                'waypoint_count': len(path),
                'validation': {'is_safe': validation.is_safe, 'messages': validation.messages},
                'data_recorded': {
                    'prepare_samples': len(recorded_data.get('prepare_data', {}).get('time', [])),
                    'target_samples': len(recorded_data.get('target_data', {}).get('time', []))
                }
            }
            with open(summary_path, "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            
            lines = [
                "=" * 70, "Session Summary", "=" * 70,
                f"\nTimestamp: {self.session_timestamp}", f"Robot IP: {self.config.ip}",
                f"\nCurrent joints (deg): {current_joints_deg}",
                f"Target joints (deg): {target_joints_deg}",
                f"\nWaypoints planned: {len(path)}",
                f"Safety status: {'✓ SAFE' if validation.is_safe else '✗ UNSAFE'}",
                f"\nData recorded:",
                f"  Prepare point samples: {summary['data_recorded']['prepare_samples']}",
                f"  Target point samples: {summary['data_recorded']['target_samples']}"
            ]
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write("\n".join(lines))
            self._log(f"  ✓ Saved session summary")
        except Exception as e:
            self._log(f"  ✗ Failed to save session summary: {e}")

    def _save_profile_visualizations(self, profile: dict, path, suffix=""):
        """Generate and save predicted time profile visualizations."""
        if self.session_dir is None:
            return
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            self._log("  ⚠ matplotlib not available; skipping visualizations.")
            return
        
        t = profile.get("time", [])
        joints = profile.get("joints_deg", [])
        vels = profile.get("joint_vel_deg_s", [])

        if not t or len(joints) != 6:
            return
        
        fig1, ax1 = plt.subplots(figsize=(12, 6))
        for j in range(6):
            ax1.plot(t, joints[j], label=f"J{j+1}", linewidth=1.5)
        ax1.set_xlabel("Time (s)", fontsize=11)
        ax1.set_ylabel("Joint Angle (deg)", fontsize=11)
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc="best", ncol=3)
        ax1.set_title("Predicted Joint Angles vs Time", fontsize=12, fontweight='bold')
        fig1.tight_layout()
        fig1.savefig(self.session_dir / f"predicted_joint_angles{suffix}.png", dpi=200, bbox_inches='tight')
        plt.close(fig1)
        self._log(f"  ✓ Saved predicted joint angles plot")

        if vels and len(vels) == 6:
            fig2, ax2 = plt.subplots(figsize=(12, 6))
            for j in range(6):
                ax2.plot(t, vels[j], label=f"J{j+1}", linewidth=1.5)
            ax2.set_xlabel("Time (s)", fontsize=11)
            ax2.set_ylabel("Joint Velocity (deg/s)", fontsize=11)
            ax2.grid(True, alpha=0.3)
            ax2.legend(loc="best", ncol=3)
            ax2.set_title("Predicted Joint Velocities vs Time", fontsize=12, fontweight='bold')
            fig2.tight_layout()
            fig2.savefig(self.session_dir / f"predicted_joint_velocities{suffix}.png", dpi=200, bbox_inches='tight')
            plt.close(fig2)
            self._log(f"  ✓ Saved predicted joint velocities plot")
        
        self._save_waypoints_visualization(path, suffix)
    
    def _save_waypoints_visualization(self, path, suffix=""):
        """Visualize waypoints."""
        if self.session_dir is None or not path:
            return
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            return
        
        num_wps = len(path)
        indices = list(range(num_wps))
        q_deg_per_wp = [rad_to_deg_list(wp.q_rad) for wp in path]
        joints_deg = [[q[j] for q in q_deg_per_wp] for j in range(6)]
        labels = [wp.name or f"wp_{i}" for i, wp in enumerate(path)]
        
        fig, ax = plt.subplots(figsize=(12, 6))
        for j in range(6):
            ax.plot(indices, joints_deg[j], marker="o", label=f"J{j+1}", linewidth=1.5, markersize=8)
        ax.set_xlabel("Waypoint Index", fontsize=11)
        ax.set_ylabel("Joint Angle (deg)", fontsize=11)
        ax.set_xticks(indices)
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="best", ncol=3)
        ax.set_title("Planned Waypoints (Joint Angles)", fontsize=12, fontweight='bold')
        fig.tight_layout()
        fig.savefig(self.session_dir / f"waypoints_visualization{suffix}.png", dpi=200, bbox_inches='tight')
        plt.close(fig)
        self._log(f"  ✓ Saved waypoints visualization")
    
    def _save_comprehensive_real_data_visualizations(self, real_data: dict, path):
        """Generate comprehensive visualizations from real execution data."""
        if self.session_dir is None:
            return
        try:
            import matplotlib.pyplot as plt
            import numpy as np
        except ImportError:
            self._log("  ⚠ matplotlib/numpy not available; skipping visualizations.")
            return
        
        t = real_data.get("time", [])
        if not t or len(t) == 0:
            self._log("  ⚠ No time data available; skipping visualizations.")
            return
        
        self._log("  Generating comprehensive real data visualizations...")
        self._plot_joint_angles_and_velocities(real_data, t)
        if real_data.get("joint_currents") and len(real_data["joint_currents"]) > 0:
            self._plot_joint_currents(real_data, t)
        if real_data.get("tcp_pose") and len(real_data["tcp_pose"]) > 0:
            self._plot_tcp_pose(real_data, t)
        if real_data.get("tcp_speed") and len(real_data["tcp_speed"]) > 0:
            self._plot_tcp_speed(real_data, t)
        self._plot_data_statistics(real_data, t)
        if real_data.get("joint_velocities_deg_s") and len(real_data["joint_velocities_deg_s"]) > 0:
            self._plot_motion_analysis(real_data, t)
        self._log("  ✓ Comprehensive visualizations completed")
    
    def _plot_joint_angles_and_velocities(self, real_data: dict, t: list):
        """Plot joint angles and velocities."""
        try:
            import matplotlib.pyplot as plt
            
            joints_deg = real_data.get("joints_deg", [])
            vels_deg_s = real_data.get("joint_velocities_deg_s", [])
            if not joints_deg:
                return
            
            joints = [[sample[j] for sample in joints_deg] for j in range(6)] if isinstance(joints_deg[0], list) else [[sample[j] for sample in joints_deg] for j in range(6)]
            vels = None
            if vels_deg_s:
                if isinstance(vels_deg_s[0], list) and len(vels_deg_s[0]) == 6:
                    vels = [[sample[j] for sample in vels_deg_s] for j in range(6)]
                elif len(vels_deg_s) == 6:
                    vels = vels_deg_s
            
            fig, axes = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
            ax1, ax2 = axes[0], axes[1]
            
            for j in range(6):
                if len(joints[j]) == len(t):
                    ax1.plot(t, joints[j], label=f"J{j+1}", linewidth=1.5)
            ax1.set_ylabel("Joint Angle (deg)", fontsize=11)
            ax1.grid(True, alpha=0.3)
            ax1.legend(loc="best", ncol=3)
            ax1.set_title("Joint Angles vs Time (Real Data)", fontsize=12, fontweight='bold')
            
            if vels and len(vels) == 6:
                for j in range(6):
                    if len(vels[j]) == len(t):
                        ax2.plot(t, vels[j], label=f"J{j+1}", linewidth=1.5)
            ax2.set_xlabel("Time (s)", fontsize=11)
            ax2.set_ylabel("Joint Velocity (deg/s)", fontsize=11)
            ax2.grid(True, alpha=0.3)
            ax2.legend(loc="best", ncol=3)
            ax2.set_title("Joint Velocities vs Time (Real Data)", fontsize=12, fontweight='bold')
            
            fig.tight_layout()
            fig.savefig(self.session_dir / "real_joint_angles_and_velocities.png", dpi=200, bbox_inches='tight')
            plt.close(fig)
            self._log(f"    ✓ Saved joint angles and velocities plot")
        except Exception as e:
            self._log(f"    ✗ Failed to plot joint angles and velocities: {e}")
    
    def _plot_joint_currents(self, real_data: dict, t: list):
        """Plot joint currents."""
        try:
            import matplotlib.pyplot as plt
            
            currents = real_data.get("joint_currents", [])
            if not currents:
                return
            
            current_data = [[sample[j] for sample in currents] for j in range(6)] if isinstance(currents[0], list) else (currents if len(currents) == 6 else None)
            if not current_data:
                return
            
            fig, ax = plt.subplots(figsize=(12, 6))
            for j in range(6):
                if len(current_data[j]) == len(t):
                    ax.plot(t, current_data[j], label=f"J{j+1}", linewidth=1.5)
            ax.set_xlabel("Time (s)", fontsize=11)
            ax.set_ylabel("Joint Current/Torque (Nm)", fontsize=11)
            ax.grid(True, alpha=0.3)
            ax.legend(loc="best", ncol=3)
            ax.set_title("Joint Currents/Torques vs Time (Real Data)", fontsize=12, fontweight='bold')
            fig.tight_layout()
            fig.savefig(self.session_dir / "real_joint_currents.png", dpi=200, bbox_inches='tight')
            plt.close(fig)
            self._log(f"    ✓ Saved joint currents plot")
        except Exception as e:
            self._log(f"    ✗ Failed to plot joint currents: {e}")
    
    def _plot_tcp_pose(self, real_data: dict, t: list):
        """Plot TCP pose."""
        try:
            import matplotlib.pyplot as plt
            
            tcp_pose = real_data.get("tcp_pose", [])
            if not tcp_pose:
                return
            
            positions = [[p[i] for p in tcp_pose] for i in range(3)]
            orientations = [[p[i] for p in tcp_pose] for i in range(3, 6)]
            
            fig, axes = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
            ax1, ax2 = axes[0], axes[1]
            
            labels_pos, colors_pos = ['X', 'Y', 'Z'], ['r', 'g', 'b']
            for i in range(3):
                if len(positions[i]) == len(t):
                    ax1.plot(t, positions[i], label=labels_pos[i], color=colors_pos[i], linewidth=1.5)
            ax1.set_ylabel("TCP Position (m)", fontsize=11)
            ax1.grid(True, alpha=0.3)
            ax1.legend(loc="best")
            ax1.set_title("TCP Position vs Time (Real Data)", fontsize=12, fontweight='bold')
            
            labels_rot, colors_rot = ['RX', 'RY', 'RZ'], ['orange', 'purple', 'brown']
            for i in range(3):
                if len(orientations[i]) == len(t):
                    ax2.plot(t, orientations[i], label=labels_rot[i], color=colors_rot[i], linewidth=1.5)
            ax2.set_xlabel("Time (s)", fontsize=11)
            ax2.set_ylabel("TCP Orientation (rad)", fontsize=11)
            ax2.grid(True, alpha=0.3)
            ax2.legend(loc="best")
            ax2.set_title("TCP Orientation vs Time (Real Data)", fontsize=12, fontweight='bold')
            
            fig.tight_layout()
            fig.savefig(self.session_dir / "real_tcp_pose.png", dpi=200, bbox_inches='tight')
            plt.close(fig)
            self._log(f"    ✓ Saved TCP pose plot")
        except Exception as e:
            self._log(f"    ✗ Failed to plot TCP pose: {e}")
    
    def _plot_tcp_speed(self, real_data: dict, t: list):
        """Plot TCP speed."""
        try:
            import matplotlib.pyplot as plt
            
            tcp_speed = real_data.get("tcp_speed", [])
            if not tcp_speed:
                return
            
            linear = [[v[i] for v in tcp_speed] for i in range(3)]
            angular = [[v[i] for v in tcp_speed] for i in range(3, 6)]
            
            fig, axes = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
            ax1, ax2 = axes[0], axes[1]
            
            labels_lin, colors_lin = ['VX', 'VY', 'VZ'], ['r', 'g', 'b']
            for i in range(3):
                if len(linear[i]) == len(t):
                    ax1.plot(t, linear[i], label=labels_lin[i], color=colors_lin[i], linewidth=1.5)
            ax1.set_ylabel("TCP Linear Velocity (m/s)", fontsize=11)
            ax1.grid(True, alpha=0.3)
            ax1.legend(loc="best")
            ax1.set_title("TCP Linear Velocity vs Time (Real Data)", fontsize=12, fontweight='bold')
            
            labels_ang, colors_ang = ['WX', 'WY', 'WZ'], ['orange', 'purple', 'brown']
            for i in range(3):
                if len(angular[i]) == len(t):
                    ax2.plot(t, angular[i], label=labels_ang[i], color=colors_ang[i], linewidth=1.5)
            ax2.set_xlabel("Time (s)", fontsize=11)
            ax2.set_ylabel("TCP Angular Velocity (rad/s)", fontsize=11)
            ax2.grid(True, alpha=0.3)
            ax2.legend(loc="best")
            ax2.set_title("TCP Angular Velocity vs Time (Real Data)", fontsize=12, fontweight='bold')
            
            fig.tight_layout()
            fig.savefig(self.session_dir / "real_tcp_speed.png", dpi=200, bbox_inches='tight')
            plt.close(fig)
            self._log(f"    ✓ Saved TCP speed plot")
        except Exception as e:
            self._log(f"    ✗ Failed to plot TCP speed: {e}")
    
    def _plot_data_statistics(self, real_data: dict, t: list):
        """Plot data statistics summary."""
        try:
            import matplotlib.pyplot as plt
            import numpy as np
            
            joints_deg = real_data.get("joints_deg", [])
            vels_deg_s = real_data.get("joint_velocities_deg_s", [])
            if not joints_deg or not isinstance(joints_deg[0], list):
                return
            
            joints = [[sample[j] for sample in joints_deg] for j in range(6)]
            vels = None
            if vels_deg_s:
                if isinstance(vels_deg_s[0], list) and len(vels_deg_s[0]) == 6:
                    vels = [[sample[j] for sample in vels_deg_s] for j in range(6)]
                elif len(vels_deg_s) == 6:
                    vels = vels_deg_s
            
            fig, axes = plt.subplots(2, 2, figsize=(14, 10))
            ax1, ax2, ax3, ax4 = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
            
            if vels:
                max_vels = [max(abs(v) for v in vels[j]) if len(vels[j]) > 0 else 0.0 for j in range(6)]
                joints_labels = [f"J{j+1}" for j in range(6)]
                bars = ax1.bar(joints_labels, max_vels, color='steelblue', alpha=0.7)
                ax1.set_ylabel("Max Velocity (deg/s)", fontsize=10)
                ax1.set_title("Maximum Joint Velocities", fontsize=11, fontweight='bold')
                ax1.grid(True, alpha=0.3, axis='y')
                for bar, val in zip(bars, max_vels):
                    ax1.text(bar.get_x() + bar.get_width()/2., bar.get_height(), f'{val:.2f}', ha='center', va='bottom', fontsize=9)
            
            angle_ranges = [(max(joints[j]) - min(joints[j])) if len(joints[j]) > 0 else 0.0 for j in range(6)]
            joints_labels = [f"J{j+1}" for j in range(6)]
            bars = ax2.bar(joints_labels, angle_ranges, color='coral', alpha=0.7)
            ax2.set_ylabel("Angle Range (deg)", fontsize=10)
            ax2.set_title("Joint Angle Ranges", fontsize=11, fontweight='bold')
            ax2.grid(True, alpha=0.3, axis='y')
            for bar, val in zip(bars, angle_ranges):
                ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height(), f'{val:.2f}', ha='center', va='bottom', fontsize=9)
            
            if len(t) > 1:
                dt_samples = np.diff(t)
                ax3.hist(dt_samples, bins=20, color='green', alpha=0.7, edgecolor='black')
                ax3.set_xlabel("Sampling Interval (s)", fontsize=10)
                ax3.set_ylabel("Frequency", fontsize=10)
                ax3.set_title(f"Sampling Interval Distribution\n(Mean: {np.mean(dt_samples):.3f}s)", fontsize=11, fontweight='bold')
                ax3.grid(True, alpha=0.3, axis='y')
            
            data_types = ['Time', 'Joints', 'Velocities']
            data_counts = [len(t), len(joints_deg) if joints_deg else 0, len(vels_deg_s) if vels_deg_s else 0]
            bars = ax4.bar(data_types, data_counts, color=['blue', 'green', 'orange'], alpha=0.7)
            ax4.set_ylabel("Sample Count", fontsize=10)
            ax4.set_title("Data Completeness", fontsize=11, fontweight='bold')
            ax4.grid(True, alpha=0.3, axis='y')
            for bar, val in zip(bars, data_counts):
                ax4.text(bar.get_x() + bar.get_width()/2., bar.get_height(), f'{int(val)}', ha='center', va='bottom', fontsize=10, fontweight='bold')
            
            fig.tight_layout()
            fig.savefig(self.session_dir / "real_data_statistics.png", dpi=200, bbox_inches='tight')
            plt.close(fig)
            self._log(f"    ✓ Saved data statistics plot")
        except Exception as e:
            self._log(f"    ✗ Failed to plot data statistics: {e}")
    
    def _plot_motion_analysis(self, real_data: dict, t: list):
        """Plot motion detection and analysis."""
        try:
            import matplotlib.pyplot as plt
            import numpy as np
            
            joints_deg = real_data.get("joints_deg", [])
            vels_deg_s = real_data.get("joint_velocities_deg_s", [])
            if not joints_deg or not vels_deg_s:
                return
            
            if isinstance(vels_deg_s[0], list) and len(vels_deg_s[0]) == 6:
                vels = [[sample[j] for sample in vels_deg_s] for j in range(6)]
            elif len(vels_deg_s) == 6:
                vels = vels_deg_s
            else:
                return
            
            motion_threshold = 0.1
            is_moving = []
            max_vel_per_sample = []
            for i in range(len(t)):
                if i < len(vels[0]):
                    max_vel = max(abs(vels[j][i]) for j in range(6) if i < len(vels[j]))
                    max_vel_per_sample.append(max_vel)
                    is_moving.append(max_vel > motion_threshold)
                else:
                    max_vel_per_sample.append(0.0)
                    is_moving.append(False)
            
            fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
            ax1, ax2 = axes[0], axes[1]
            
            ax1.plot(t, [1 if m else 0 for m in is_moving], 'r-', linewidth=2, label='Moving')
            ax1.fill_between(t, 0, [1 if m else 0 for m in is_moving], alpha=0.3, color='red')
            ax1.set_ylabel("Motion Status", fontsize=10)
            ax1.set_ylim(-0.1, 1.1)
            ax1.set_title(f"Motion Detection (Threshold: {motion_threshold} deg/s)\n" +
                         f"Moving: {sum(is_moving)}/{len(is_moving)} samples ({100*sum(is_moving)/len(is_moving):.1f}%)",
                         fontsize=11, fontweight='bold')
            ax1.grid(True, alpha=0.3)
            ax1.legend()
            
            ax2.plot(t, max_vel_per_sample, 'b-', linewidth=1.5, label='Max joint velocity')
            ax2.axhline(motion_threshold, color='r', linestyle='--', linewidth=1, label=f'Threshold ({motion_threshold} deg/s)')
            ax2.set_xlabel("Time (s)", fontsize=10)
            ax2.set_ylabel("Max Velocity (deg/s)", fontsize=10)
            ax2.set_title("Maximum Joint Velocity Over Time", fontsize=11, fontweight='bold')
            ax2.grid(True, alpha=0.3)
            ax2.legend()
            
            fig.tight_layout()
            fig.savefig(self.session_dir / "real_motion_analysis.png", dpi=200, bbox_inches='tight')
            plt.close(fig)
            self._log(f"    ✓ Saved motion analysis plot")
        except Exception as e:
            self._log(f"    ✗ Failed to plot motion analysis: {e}")


def main():
    """
    Main entry point for UR10 MoveJ control system.
    
    Workflow:
    1. Initialize system and connect to robot
    2. Read current position, move to initial if needed
    3. Get target from Layer3SVA (test mode or workflow)
    4. Plan path: initial -> prepare -> target
    5. Validate path safety
    6. Execute path with real-time monitoring
    7. Save execution data and generate visualizations
    """
    print("=" * 70)
    print("UR10 MoveJ Control System - Starting...")
    print("=" * 70)
    
    system = UR10MoveJSystem()
    try:
        system.run_simplified_workflow()
        print("\n" + "=" * 70)
        print("Program completed successfully")
        print("=" * 70)
    except KeyboardInterrupt:
        print("\n\nProgram interrupted by user")
    except Exception as e:
        print(f"\n✗ Fatal error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
