"""Layer 4 CGC GUI Service: Connects Execution Panel with core system for robot control, path planning, and motion execution."""

import sys
import os
import threading
import time
import math
import traceback
from typing import Optional, Dict, Any, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from Layer4CGC_core import UR10MoveJSystem
from Layer4CGC_movej_planner import deg_to_rad_list, rad_to_deg_list, PathValidationResult, JointWaypoint


class Layer4CGCGUIService:
    def __init__(self, execution_panel):
        self.execution_panel = execution_panel
        self.core_system: Optional[UR10MoveJSystem] = None
        self.is_connected = False
        self.current_path: Optional[List[JointWaypoint]] = None
        self.path_validation: Optional[PathValidationResult] = None
        self.target_tcp: Optional[Dict[str, Any]] = None
        self.current_joints_deg: Optional[List[float]] = None
        self.target_joints_deg: Optional[List[float]] = None
        self._connect_signals()

    def _connect_signals(self):
        self.execution_panel.start_robot_btn.clicked.connect(self.on_start_robot)
        self.execution_panel.confirm_move_btn.clicked.connect(self.on_confirm_move)
        self.execution_panel.confirm_completion_btn.clicked.connect(self.on_confirm_completion)

    def _update_robot_status(self, status: str, ip: str = None, position: str = None, tcp: str = None):
        self.execution_panel.update_robot_status(status, ip=ip, position=position, tcp=tcp)

    def _append_robot_status(self, text: str):
        current_text = self.execution_panel.robot_status_text.toPlainText()
        self.execution_panel.robot_status_text.setPlainText(f"{current_text}\n{text}" if current_text else text)
        self.execution_panel.robot_status_text.verticalScrollBar().setValue(
            self.execution_panel.robot_status_text.verticalScrollBar().maximum()
        )

    def _update_motion_path(self, initial_deg: List[float], prepare_deg: List[float], target_deg: List[float]):
        format_joints = lambda d: ", ".join([f"{x:.2f}" for x in d])
        self.execution_panel.initial_point_label.setText(f"Initial: {format_joints(initial_deg)}")
        self.execution_panel.ready_point_label.setText(f"Ready: {format_joints(prepare_deg)}")
        self.execution_panel.target_point_label.setText(f"Target: {format_joints(target_deg)}")

    def _update_result_image(self, image_path: Optional[str] = None):
        if image_path and os.path.exists(image_path):
            try:
                from PyQt5.QtGui import QPixmap
                from PyQt5.QtCore import Qt
                pixmap = QPixmap(str(image_path))
                if not pixmap.isNull():
                    self.execution_panel.result_image_label.setPixmap(
                        pixmap.scaled(self.execution_panel.result_image_label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
                    )
                else:
                    self.execution_panel.result_image_label.clear()
                    self.execution_panel.result_image_label.setText("Failed to load image")
            except ImportError:
                self.execution_panel.result_image_label.clear()
                self.execution_panel.result_image_label.setText("PyQt5 not available")
        else:
            self.execution_panel.result_image_label.clear()
            self.execution_panel.result_image_label.setText("No image available")

    def _update_motion_safety_status(self, is_safe: bool):
        self.execution_panel.update_motion_safety_status("Motion Path Safe!" if is_safe else "UNSAFE")

    def _append_motion_monitoring(self, text: str):
        current_text = self.execution_panel.motion_monitoring_text.toPlainText()
        self.execution_panel.motion_monitoring_text.setPlainText(f"{current_text}\n{text}" if current_text else text)
        self.execution_panel.motion_monitoring_text.verticalScrollBar().setValue(
            self.execution_panel.motion_monitoring_text.verticalScrollBar().maximum()
        )

    def on_start_robot(self):
        if self.is_connected:
            self._append_robot_status("Robot already connected")
            return

        try:
            self.core_system = UR10MoveJSystem()
            
            # Connect to robot
            self._update_robot_status("Connecting...")
            self._append_robot_status("Connecting to state port (30003)...")
            if not self.core_system.state_reader.connect(timeout=3.0):
                self._update_robot_status("Failed to connect to state port")
                return
            self._append_robot_status("✓ Connected to state port (read-only)")
            
            self._append_robot_status("Connecting to command port (30002)...")
            if not self.core_system.controller.connect():
                self._update_robot_status("Failed to connect to command port")
                self.core_system.state_reader.disconnect()
                return
            self._append_robot_status("✓ Connected to command port")
            self.is_connected = True
            
            # Store connection info
            self.robot_ip = self.core_system.config.ip
            self.command_port = self.core_system.config.command_port
            self.state_port = 30003
            status_message = f"✓ Robot connected successfully\nIP Address: {self.robot_ip}\nState Port: {self.state_port} (read-only)\nCommand Port: {self.command_port}"
            self.execution_panel.update_robot_status(status_message, ip=self.robot_ip)
            
            # Read current position
            self._append_robot_status("Reading current position...")
            self.current_joints_deg = self.core_system.state_reader.get_current_joints_deg(max_attempts=5)
            if not self.current_joints_deg or len(self.current_joints_deg) != 6:
                self._append_robot_status("✗ Failed to read current joints")
                initial_deg = self.core_system.config.named_positions_deg.get("Initial")
                if initial_deg:
                    self.current_joints_deg = initial_deg
                    self._append_robot_status("Using initial position as current")
                else:
                    self._update_robot_status("No initial position configured")
                    return
            else:
                pos_str = ", ".join([f"{d:.2f}" for d in self.current_joints_deg])
                self._append_robot_status(f"✓ Current joints (deg): {pos_str}")
            
            # Get target from Layer3SVA
            self._append_robot_status("Getting target coordinates from Layer3SVA...")
            self.target_tcp = self.core_system.get_layer3sva_target(test_mode=False)
            if not self.target_tcp:
                self._append_robot_status("✗ Failed to get target coordinates")
                self._update_robot_status("Failed to get target")
                return
            
            # Convert target TCP to joint angles
            if self.target_tcp.get('joints_deg'):
                self.target_joints_deg = self.target_tcp['joints_deg']
                self._append_robot_status("Using joint angles from key_points_records")
            else:
                self._append_robot_status("Converting TCP pose to joint angles...")
                current_joints_rad = deg_to_rad_list(self.current_joints_deg)
                target_joints_rad = self.core_system.tcp_pose_to_joint_angles(
                    self.target_tcp['x_3d'], self.target_tcp['y_3d'], self.target_tcp['z_3d'],
                    self.target_tcp['rx'], self.target_tcp['ry'], self.target_tcp['rz'],
                    q_near=current_joints_rad
                )
                if not target_joints_rad:
                    self._append_robot_status("✗ Failed to convert TCP pose to joint angles")
                    self._update_robot_status("Failed to convert target")
                    return
                self.target_joints_deg = rad_to_deg_list(target_joints_rad)
            self._append_robot_status(f"✓ Target joints (deg): {', '.join([f'{d:.2f}' for d in self.target_joints_deg])}")
            
            # Get initial and prepare points
            initial_deg = self.core_system.config.named_positions_deg.get("Initial")
            prepare_deg = self.core_system.config.named_positions_deg.get("prepare")
            if not initial_deg or not prepare_deg:
                self._append_robot_status("✗ Missing initial or prepare position")
                return
            self._update_motion_path(initial_deg, prepare_deg, self.target_joints_deg)
            
            # Plan path
            self._append_robot_status("Planning path: initial -> prepare -> target...")
            self.current_path = self.core_system.planner.plan_path(
                current_q_rad=deg_to_rad_list(self.current_joints_deg),
                target_q_deg=self.target_joints_deg,
                use_prepare=True,
                target_name="target_from_layer3sva",
            )
            self._append_robot_status(f"✓ Planned {len(self.current_path)} waypoints")
            
            # Validate path safety
            self._append_robot_status("Validating path safety...")
            self.path_validation = self.core_system.planner.validate_path(self.current_path)
            self._update_motion_safety_status(self.path_validation.is_safe)
            
            # Generate predicted time profile and visualizations
            self._append_robot_status("Generating predicted time profile...")
            try:
                if self.core_system.session_dir is None:
                    self.core_system._start_new_session()
                profile = self.core_system.planner.build_time_profile(self.current_path, segment_time=2.0, dt=0.05)
                self.core_system._save_time_profile_data(profile)
                self.core_system._save_profile_visualizations(profile, self.current_path, suffix="_predicted")
                if self.core_system.session_dir:
                    image_path = self.core_system.session_dir / "predicted_joint_angles_predicted.png"
                    if image_path.exists():
                        self._update_result_image(str(image_path))
                        self._append_robot_status("✓ Result visualization generated and displayed")
                    else:
                        self._append_robot_status("⚠ Image file not found after generation")
            except Exception as e:
                self._append_robot_status(f"⚠ Failed to generate visualization: {e}")
                base_log_dir = self.core_system.base_log_dir
                if base_log_dir.exists():
                    for session_dir in sorted([d for d in base_log_dir.iterdir() if d.is_dir()], reverse=True):
                        image_path = session_dir / "predicted_joint_angles_predicted.png"
                        if image_path.exists():
                            self._update_result_image(str(image_path))
                            break
            
            self._append_robot_status("✓ Path passes safety checks" if self.path_validation.is_safe else "✗ Path has safety issues - check Analysis Report")
            
            # Update status to Ready
            pos_str = ", ".join([f"{d:.2f}" for d in self.current_joints_deg]) if self.current_joints_deg else "N/A"
            ready_status = f"✓ Robot connected successfully\nIP Address: {self.robot_ip}\nState Port: {self.state_port} (read-only)\nCommand Port: {self.command_port}\n\nStatus: Ready\nCurrent Position: {pos_str}"
            self.execution_panel.update_robot_status(ready_status, ip=self.robot_ip, position=pos_str)
            
        except Exception as e:
            self._append_robot_status(f"✗ Error during robot startup: {e}")
            traceback.print_exc()

    def on_confirm_move(self):
        if not self.is_connected or not self.core_system:
            self._append_motion_monitoring("✗ Robot not connected")
            return
        if not self.current_path:
            self._append_motion_monitoring("✗ No path planned")
            return
        if not self.path_validation or not self.path_validation.is_safe:
            self._append_motion_monitoring("✗ Path is not safe - cannot execute")
            return
        
        try:
            self._append_motion_monitoring("=" * 50)
            self._append_motion_monitoring("Starting motion execution...")
            
            # Execute prepare waypoint if exists
            prepare_wp = next((wp for wp in self.current_path if wp.name == "prepare"), None)
            if prepare_wp:
                self._append_motion_monitoring("Moving to prepare point...")
                if self._execute_with_monitoring([prepare_wp], label="prepare") is None:
                    self._append_motion_monitoring("✗ Failed to move to prepare point")
                    return
                self._append_motion_monitoring("✓ Reached prepare point\nWaiting 5 seconds...")
                time.sleep(5.0)
            
            # Execute target point
            self._append_motion_monitoring("Moving to target point...")
            if self._execute_with_monitoring([self.current_path[-1]], label="target") is None:
                self._append_motion_monitoring("✗ Failed to move to target point")
                return
            self._append_motion_monitoring("✓ Reached target point\n" + "=" * 50 + "\nMotion execution completed successfully")
            
        except Exception as e:
            self._append_motion_monitoring(f"✗ Error during motion execution: {e}")
            traceback.print_exc()

    def on_confirm_completion(self):
        if not self.is_connected or not self.core_system:
            self._append_motion_monitoring("✗ Robot not connected")
            return
        
        try:
            self._append_motion_monitoring("=" * 50 + "\nReturning to initial point...")
            initial_deg = self.core_system.config.named_positions_deg.get("Initial")
            if not initial_deg:
                self._append_motion_monitoring("✗ No initial position configured")
                return
            
            success = self.core_system.controller.movej(
                q_rad=deg_to_rad_list(initial_deg),
                a=self.core_system.config.default_joint_acc_rad_s2,
                v=self.core_system.config.default_joint_vel_rad_s,
                wait_time=10.0
            )
            if success:
                self._append_motion_monitoring("✓ Returned to initial point")
                time.sleep(1.0)
                self.current_joints_deg = self.core_system.state_reader.get_current_joints_deg(max_attempts=5)
                if self.current_joints_deg:
                    pos_str = ", ".join([f"{d:.2f}" for d in self.current_joints_deg])
                    self.execution_panel.update_robot_status("At Initial", position=pos_str)
            else:
                self._append_motion_monitoring("✗ Failed to return to initial point")
        except Exception as e:
            self._append_motion_monitoring(f"✗ Error returning to initial: {e}")
            traceback.print_exc()

    def _execute_with_monitoring(self, waypoints: List[JointWaypoint], label: str = "waypoint") -> Optional[Dict[str, Any]]:
        if not waypoints:
            return None
        
        if not self.core_system.state_reader.connected:
            self._append_motion_monitoring("⚠ State reader not connected; cannot monitor execution.")
            for wp in waypoints:
                if not self.core_system.controller.movej(wp.q_rad, self.core_system.config.default_joint_acc_rad_s2, 
                                                          self.core_system.config.default_joint_vel_rad_s, wait_time=5.0):
                    return None
            return {}
        
        recorded_data = {'time': [], 'joints_deg': [], 'joint_velocities_deg_s': [], 'joint_currents': [], 
                         'tcp_pose': [], 'tcp_speed': [], 'timestamps': []}
        start_time = time.time()
        recording_active = threading.Event()
        recording_active.set()
        
        def record_loop():
            last_sample_time = start_time
            while recording_active.is_set():
                current_time = time.time()
                if current_time - last_sample_time >= 0.05:  # 50ms sampling interval
                    try:
                        state = self.core_system.state_reader.read_state(method='v3', velocity_offset=312, timeout=0.2)
                        if state:
                            relative_time = current_time - start_time
                            recorded_data['time'].append(relative_time)
                            
                            if 'joints_deg' in state:
                                joints = state['joints_deg']
                                recorded_data['joints_deg'].append(joints)
                                self._append_motion_monitoring(f"[{relative_time:.2f}s] Joints: {', '.join([f'{j:.2f}' for j in joints])}")
                            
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
                                    self._append_motion_monitoring(f"[{relative_time:.2f}s] TCP: ({tcp.get('x', 0):.3f}, {tcp.get('y', 0):.3f}, {tcp.get('z', 0):.3f})")
                                else:
                                    recorded_data['tcp_pose'].append(tcp)
                            
                            if 'tcp_speed' in state:
                                recorded_data['tcp_speed'].append(state['tcp_speed'])
                            if 'timestamp' in state:
                                recorded_data['timestamps'].append(state['timestamp'])
                    except:
                        pass
                    last_sample_time = current_time
                time.sleep(0.01)
        
        record_thread = threading.Thread(target=record_loop, daemon=True)
        record_thread.start()
        time.sleep(0.1)
        
        # Execute waypoints
        for idx, wp in enumerate(waypoints):
            wp_label = wp.name or f"{label}_{idx}"
            self._append_motion_monitoring(f"-> Executing {wp_label}...")
            if not self.core_system.controller.movej(wp.q_rad, self.core_system.config.default_joint_acc_rad_s2,
                                                      self.core_system.config.default_joint_vel_rad_s, wait_time=5.0):
                self._append_motion_monitoring(f"✗ Failed to execute {wp_label}")
                recording_active.clear()
                return None
            time.sleep(1.0)
        
        recording_active.clear()
        time.sleep(0.2)
        record_thread.join(timeout=2.0)
        self._append_motion_monitoring(f"✓ Recorded {len(recorded_data['time'])} data samples")
        return recorded_data


def main():
    """Main flow for independent testing of Layer4CGCGUIService."""
    try:
        from PyQt5.QtWidgets import QApplication, QWidget, QVBoxLayout, QPushButton, QTextEdit, QLabel, QGroupBox
        from PyQt5.QtCore import Qt
    except ImportError:
        print("Error: PyQt5 is required. Install with: pip install PyQt5")
        return
    
    # Create minimal mock ExecutionPanel for testing
    class MockExecutionPanel:
        def __init__(self):
            self.start_robot_btn = QPushButton("Start Robot")
            self.confirm_move_btn = QPushButton("Confirm Move")
            self.confirm_completion_btn = QPushButton("Confirm Completion")
            self.robot_status_text = QTextEdit()
            self.motion_monitoring_text = QTextEdit()
            self.initial_point_label = QLabel("Initial: -")
            self.ready_point_label = QLabel("Ready: -")
            self.target_point_label = QLabel("Target: -")
            self.result_image_label = QLabel("No image")
            self.motion_safety_status_label = QLabel("Status: -")
        
        def update_robot_status(self, status, ip=None, position=None, tcp=None):
            self.robot_status_text.setPlainText(status)
            if ip:
                self.robot_status_text.append(f"\nIP: {ip}")
        
        def update_motion_safety_status(self, status):
            self.motion_safety_status_label.setText(f"Safety: {status}")
    
    app = QApplication([])
    window = QWidget()
    window.setWindowTitle("Layer4CGC GUI Service Test")
    layout = QVBoxLayout()
    
    # Create mock panel
    mock_panel = MockExecutionPanel()
    
    # Add controls
    layout.addWidget(mock_panel.start_robot_btn)
    layout.addWidget(mock_panel.confirm_move_btn)
    layout.addWidget(mock_panel.confirm_completion_btn)
    
    # Add status displays
    status_group = QGroupBox("Robot Status")
    status_layout = QVBoxLayout()
    status_layout.addWidget(mock_panel.robot_status_text)
    status_group.setLayout(status_layout)
    layout.addWidget(status_group)
    
    monitoring_group = QGroupBox("Motion Monitoring")
    monitoring_layout = QVBoxLayout()
    monitoring_layout.addWidget(mock_panel.motion_monitoring_text)
    monitoring_group.setLayout(monitoring_layout)
    layout.addWidget(monitoring_group)
    
    # Add path info
    path_group = QGroupBox("Motion Path")
    path_layout = QVBoxLayout()
    path_layout.addWidget(mock_panel.initial_point_label)
    path_layout.addWidget(mock_panel.ready_point_label)
    path_layout.addWidget(mock_panel.target_point_label)
    path_layout.addWidget(mock_panel.motion_safety_status_label)
    path_group.setLayout(path_layout)
    layout.addWidget(path_group)
    
    window.setLayout(layout)
    window.resize(800, 600)
    window.show()
    
    # Create service instance
    service = Layer4CGCGUIService(mock_panel)
    print("Layer4CGC GUI Service initialized. GUI window opened.")
    print("Click 'Start Robot' to begin testing.")
    
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()

