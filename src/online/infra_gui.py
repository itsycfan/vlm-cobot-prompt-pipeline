"""
Infrastructure Layer - GUI Module.

Complete GUI design for the human-robot collaborative assembly system.
Displays comprehensive system information from all layers:
- Perception Layer: video streams, operator identification, key frames
- Decision Layer: diagnosis results, scores, problem classification
- Execution Layer: robot status, localization results
- Optimization Layer: parameter tuning history, performance metrics

Features:
- Professional dark theme with modern UI
- Real-time data updates
- Comprehensive system monitoring
- Clear layout and logical organization
- Camera switching (5 cameras: 2 fixed per operator + 1 mobile)
- Interactive control panel
"""

import sys
import os
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any, List
import json

# Check PyQt5 availability first
try:
    from PyQt5.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
        QLabel, QPushButton, QTextEdit, QTableWidget, QTableWidgetItem,
        QTabWidget, QGroupBox, QGridLayout, QScrollArea, QFrame,
        QProgressBar, QSplitter, QListWidget, QListWidgetItem,
        QComboBox, QCheckBox, QSpinBox, QDoubleSpinBox, QSizePolicy
    )
    from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal, QSize
    from PyQt5.QtGui import (
        QFont, QColor, QPalette, QPixmap, QImage, QIcon,
        QPainter, QPen, QBrush
    )
    PYQT5_AVAILABLE = True
except ImportError:
    PYQT5_AVAILABLE = False
    # Create dummy classes to avoid NameError
    class QWidget: pass
    class QLabel: pass
    class QPushButton: pass
    class QVBoxLayout: pass
    class QHBoxLayout: pass
    class QGroupBox: pass
    class QTextEdit: pass
    class QTableWidget: pass
    class QTableWidgetItem: pass
    class QProgressBar: pass
    class QSplitter: pass
    class QComboBox: pass
    class QCheckBox: pass
    class QSpinBox: pass
    class QDoubleSpinBox: pass
    class QTimer: pass
    class QApplication: pass
    class QMainWindow: pass
    print("Warning: PyQt5 not available. GUI will not work. Install with: pip install PyQt5")

try:
    import importlib
    _config_module = importlib.import_module('infra_config')
    get_config = _config_module.get_config
except ImportError:
    get_config = None

try:
    import importlib
    _log_module = importlib.import_module('infra_log')
    Logger = _log_module.Logger
except ImportError:
    Logger = None

try:
    import importlib
    _dec_core_module = importlib.import_module('Layer2STD_core')
    DecisionCore = _dec_core_module.DecisionCore
    DiagnosisResult = _dec_core_module.DiagnosisResult
except ImportError:
    DecisionCore = None
    DiagnosisResult = None


if PYQT5_AVAILABLE:
    class SystemStatusWidget(QWidget):
        """Top status bar showing system overview."""
        
        def __init__(self, parent=None):
            super().__init__(parent)
            self.init_ui()
        
        def init_ui(self):
            layout = QHBoxLayout()
            layout.setContentsMargins(10, 5, 10, 5)
            
            # System mode
            self.mode_label = QLabel("Mode: OFFLINE_TEST")
            self.mode_label.setStyleSheet("color: #00ff00; font-weight: bold; font-size: 12px;")
            layout.addWidget(self.mode_label)
            
            layout.addStretch()
            
            # Current task
            self.task_label = QLabel("Task: None")
            self.task_label.setStyleSheet("color: #ffffff; font-size: 11px;")
            layout.addWidget(self.task_label)
            
            layout.addStretch()
            
            # System status indicator
            self.status_indicator = QLabel("●")
            self.status_indicator.setStyleSheet("color: #00ff00; font-size: 16px;")
            self.status_label = QLabel("SYSTEM READY")
            self.status_label.setStyleSheet("color: #ffffff; font-weight: bold; font-size: 11px;")
            layout.addWidget(self.status_indicator)
            layout.addWidget(self.status_label)
            
            layout.addStretch()
            
            # Timestamp
            self.time_label = QLabel()
            self.time_label.setStyleSheet("color: #888888; font-size: 10px;")
            layout.addWidget(self.time_label)
            
            self.setLayout(layout)
            self.update_time()
            
            # Update time every second
            self.timer = QTimer()
            self.timer.timeout.connect(self.update_time)
            self.timer.start(1000)
        
        def update_time(self):
            """Update timestamp display."""
            current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self.time_label.setText(current_time)
        
        def set_mode(self, mode: str):
            """Set system mode."""
            self.mode_label.setText(f"Mode: {mode.upper()}")
        
        def set_task(self, task: str):
            """Set current task."""
            self.task_label.setText(f"Task: {task}")
        
        def set_status(self, status: str, color: str = "#00ff00"):
            """Set system status."""
            self.status_indicator.setStyleSheet(f"color: {color}; font-size: 16px;")
            self.status_label.setText(status.upper())


    class ControlPanel(QGroupBox):
        """Control panel for system configuration and manual control."""
        
        def __init__(self, parent=None, config=None):
            super().__init__("System Control", parent)
            self.config = config
            self.init_ui()
        
        def init_ui(self):
            layout = QVBoxLayout()
            layout.setContentsMargins(12, 18, 12, 12)
            layout.setSpacing(8)
            
            # System mode selection
            mode_layout = QVBoxLayout()
            mode_layout.setSpacing(4)
            mode_label = QLabel("System Mode:")
            mode_label.setStyleSheet("color: #b0b0b0; font-size: 11px; font-weight: normal;")
            mode_layout.addWidget(mode_label)
            self.mode_combo = QComboBox()
            self.mode_combo.addItems(["offline_test", "online_real"])
            self.mode_combo.setCurrentText("offline_test")
            self.mode_combo.setStyleSheet("""
                QComboBox {
                    background-color: #2d2d2d;
                    color: #ffffff;
                    border: 1px solid #4a4a4a;
                    border-radius: 4px;
                    padding: 6px 10px;
                    font-size: 11px;
                    min-height: 24px;
                }
                QComboBox:hover {
                    border: 1px solid #5a5a5a;
                    background-color: #353535;
                }
                QComboBox::drop-down {
                    border: none;
                    width: 20px;
                }
                QComboBox::down-arrow {
                    image: none;
                    border-left: 4px solid transparent;
                    border-right: 4px solid transparent;
                    border-top: 5px solid #888888;
                    margin-right: 5px;
                }
                QComboBox QAbstractItemView {
                    background-color: #2d2d2d;
                    color: #ffffff;
                    border: 1px solid #4a4a4a;
                    selection-background-color: #0066cc;
                    selection-color: #ffffff;
                }
            """)
            mode_layout.addWidget(self.mode_combo)
            layout.addLayout(mode_layout)
            
            # Diagnosis mode
            diag_layout = QVBoxLayout()
            diag_layout.setSpacing(4)
            diag_label = QLabel("Diagnosis Mode:")
            diag_label.setStyleSheet("color: #b0b0b0; font-size: 11px; font-weight: normal;")
            diag_layout.addWidget(diag_label)
            self.diag_combo = QComboBox()
            self.diag_combo.addItems(["observation", "intervention"])
            self.diag_combo.setCurrentText("observation")
            self.diag_combo.setStyleSheet("""
                QComboBox {
                    background-color: #2d2d2a;
                    color: #ffffff;
                    border: 1px solid #4a4a4a;
                    border-radius: 4px;
                    padding: 6px 10px;
                    font-size: 11px;
                    min-height: 24px;
                }
                QComboBox:hover {
                    border: 1px solid #5a5a5a;
                    background-color: #353535;
                }
                QComboBox::drop-down {
                    border: none;
                    width: 20px;
                }
                QComboBox::down-arrow {
                    image: none;
                    border-left: 4px solid transparent;
                    border-right: 4px solid transparent;
                    border-top: 5px solid #888888;
                    margin-right: 5px;
                }
                QComboBox QAbstractItemView {
                    background-color: #2d2d2d;
                    color: #ffffff;
                    border: 1px solid #4a4a4a;
                    selection-background-color: #0066cc;
                    selection-color: #ffffff;
                }
            """)
            diag_layout.addWidget(self.diag_combo)
            layout.addLayout(diag_layout)
            
            # Online Adaptation toggle
            self.adapt_checkbox = QCheckBox("Enable Online Adaptation")
            self.adapt_checkbox.setChecked(True)
            self.adapt_checkbox.setStyleSheet("""
                QCheckBox {
                    color: #ffffff;
                    font-size: 11px;
                    spacing: 6px;
                }
                QCheckBox::indicator {
                    width: 16px;
                    height: 16px;
                    border: 2px solid #4a4a4a;
                    border-radius: 3px;
                    background-color: #2d2d2d;
                }
                QCheckBox::indicator:hover {
                    border: 2px solid #5a5a5a;
                    background-color: #353535;
                }
                QCheckBox::indicator:checked {
                    background-color: #0066cc;
                    border: 2px solid #0088ff;
                }
            """)
            layout.addWidget(self.adapt_checkbox)
            
            layout.addSpacing(8)
            
            # Buttons
            button_layout = QVBoxLayout()
            button_layout.setSpacing(6)
            
            self.start_btn = QPushButton("▶ Start System")
            self.start_btn.setStyleSheet("""
                QPushButton {
                    background-color: #00a86b;
                    color: #ffffff;
                    border: none;
                    border-radius: 5px;
                    padding: 10px;
                    font-weight: bold;
                    font-size: 12px;
                    min-height: 32px;
                }
                QPushButton:hover {
                    background-color: #00c47a;
                }
                QPushButton:pressed {
                    background-color: #008a5a;
                }
            """)
            button_layout.addWidget(self.start_btn)
            
            self.stop_btn = QPushButton("■ Stop System")
            self.stop_btn.setStyleSheet("""
                QPushButton {
                    background-color: #d32f2f;
                    color: #ffffff;
                    border: none;
                    border-radius: 5px;
                    padding: 10px;
                    font-weight: bold;
                    font-size: 12px;
                    min-height: 32px;
                }
                QPushButton:hover {
                    background-color: #f44336;
                }
                QPushButton:pressed {
                    background-color: #b71c1c;
                }
            """)
            button_layout.addWidget(self.stop_btn)
            
            self.refresh_btn = QPushButton("↻ Refresh Data")
            self.refresh_btn.setStyleSheet("""
                QPushButton {
                    background-color: #424242;
                    color: #ffffff;
                    border: none;
                    border-radius: 5px;
                    padding: 10px;
                    font-weight: normal;
                    font-size: 12px;
                    min-height: 32px;
                }
                QPushButton:hover {
                    background-color: #525252;
                }
                QPushButton:pressed {
                    background-color: #323232;
                }
            """)
            button_layout.addWidget(self.refresh_btn)
            
            layout.addLayout(button_layout)
            layout.addStretch()
            
            self.setLayout(layout)


    class ScoreDisplayWidget(QWidget):
        """Widget for displaying three-dimensional scores."""
        
        def __init__(self, parent=None):
            super().__init__(parent)
            self.init_ui()
        
        def init_ui(self):
            layout = QVBoxLayout()
            layout.setContentsMargins(5, 5, 5, 5)
            
            # Title
            title = QLabel("Diagnosis Scores")
            title.setStyleSheet("color: #ffffff; font-weight: bold; font-size: 12px;")
            title.setAlignment(Qt.AlignCenter)
            layout.addWidget(title)
            
            # Score bars
            self.safety_bar = self.create_score_bar("Safety", 0.0)
            self.spatial_bar = self.create_score_bar("Spatial", 0.0)
            self.operation_bar = self.create_score_bar("Operation", 0.0)
            self.overall_bar = self.create_score_bar("Overall", 0.0)
            
            layout.addWidget(self.safety_bar)
            layout.addWidget(self.spatial_bar)
            layout.addWidget(self.operation_bar)
            layout.addWidget(self.overall_bar)
            
            self.setLayout(layout)
        
        def create_score_bar(self, label: str, value: float) -> QWidget:
            """Create a score bar widget."""
            widget = QWidget()
            layout = QHBoxLayout()
            layout.setContentsMargins(0, 2, 0, 2)
            
            # Label
            label_widget = QLabel(label)
            label_widget.setStyleSheet("color: #cccccc; font-size: 10px;")
            label_widget.setFixedWidth(60)
            layout.addWidget(label_widget)
            
            # Progress bar
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(int(value))
            bar.setFormat(f"{value:.1f}%")
            bar.setStyleSheet("""
                QProgressBar {
                    border: 1px solid #4a4a4d;
                    border-radius: 4px;
                    text-align: center;
                    color: #ffffff;
                    background-color: #1e1e20;
                    font-size: 10px;
                    font-weight: bold;
                    height: 20px;
                }
                QProgressBar::chunk {
                    background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                        stop:0 #00aaff, stop:1 #0088ff);
                    border-radius: 3px;
                }
            """)
            layout.addWidget(bar)
            
            widget.setLayout(layout)
            return widget
        
        def update_scores(self, safety: float, spatial: float, operation: float, overall: float):
            """Update score displays."""
            self.safety_bar.layout().itemAt(1).widget().setValue(int(safety))
            self.safety_bar.layout().itemAt(1).widget().setFormat(f"{safety:.1f}%")
            
            self.spatial_bar.layout().itemAt(1).widget().setValue(int(spatial))
            self.spatial_bar.layout().itemAt(1).widget().setFormat(f"{spatial:.1f}%")
            
            self.operation_bar.layout().itemAt(1).widget().setValue(int(operation))
            self.operation_bar.layout().itemAt(1).widget().setFormat(f"{operation:.1f}%")
            
            self.overall_bar.layout().itemAt(1).widget().setValue(int(overall))
            self.overall_bar.layout().itemAt(1).widget().setFormat(f"{overall:.1f}%")


    class ProblemListWidget(QWidget):
        """Widget for displaying problem classification."""
        
        def __init__(self, parent=None):
            super().__init__(parent)
            self.init_ui()
        
        def init_ui(self):
            layout = QVBoxLayout()
            layout.setContentsMargins(5, 5, 5, 5)
            
            # Title
            title = QLabel("Problem Classification")
            title.setStyleSheet("color: #ffffff; font-weight: bold; font-size: 12px;")
            title.setAlignment(Qt.AlignCenter)
            layout.addWidget(title)
            
            # Problem counts
            self.critical_label = QLabel("CRITICAL: 0")
            self.critical_label.setStyleSheet("color: #ff0000; font-weight: bold; font-size: 11px;")
            layout.addWidget(self.critical_label)
            
            self.major_label = QLabel("MAJOR: 0")
            self.major_label.setStyleSheet("color: #ff8800; font-weight: bold; font-size: 11px;")
            layout.addWidget(self.major_label)
            
            self.minor_label = QLabel("MINOR: 0")
            self.minor_label.setStyleSheet("color: #ffaa00; font-size: 11px;")
            layout.addWidget(self.minor_label)
            
            self.negligible_label = QLabel("NEGLIGIBLE: 0")
            self.negligible_label.setStyleSheet("color: #888888; font-size: 11px;")
            layout.addWidget(self.negligible_label)
            
            layout.addStretch()
            self.setLayout(layout)
        
        def update_counts(self, critical: int, major: int, minor: int, negligible: int):
            """Update problem counts."""
            self.critical_label.setText(f"CRITICAL: {critical}")
            self.major_label.setText(f"MAJOR: {major}")
            self.minor_label.setText(f"MINOR: {minor}")
            self.negligible_label.setText(f"NEGLIGIBLE: {negligible}")


    class PerceptionPanel(QGroupBox):
        """Perception layer information panel with key frames."""
        
        def __init__(self, parent=None):
            super().__init__("Perception Layer", parent)
            self.init_ui()
        
        def init_ui(self):
            layout = QVBoxLayout()
            layout.setContentsMargins(10, 15, 10, 10)
            
            # Operator identification
            op_group = QGroupBox("Operator Identification")
            op_layout = QVBoxLayout()
            
            self.operator_id_label = QLabel("Operator ID: Unknown")
            self.operator_id_label.setStyleSheet("color: #00ff00; font-size: 11px;")
            op_layout.addWidget(self.operator_id_label)
            
            self.signature_label = QLabel("Signature: Not detected")
            self.signature_label.setStyleSheet("color: #cccccc; font-size: 10px;")
            op_layout.addWidget(self.signature_label)
            
            op_group.setLayout(op_layout)
            layout.addWidget(op_group)
            
            # Frame extraction status
            frame_group = QGroupBox("Frame Extraction")
            frame_layout = QVBoxLayout()
            
            self.key_frames_label = QLabel("Key Frames: 0/8")
            self.key_frames_label.setStyleSheet("color: #ffffff; font-size: 11px;")
            frame_layout.addWidget(self.key_frames_label)
            
            self.ref_frames_label = QLabel("Reference Frames: 0/6")
            self.ref_frames_label.setStyleSheet("color: #ffffff; font-size: 11px;")
            frame_layout.addWidget(self.ref_frames_label)
            
            frame_group.setLayout(frame_layout)
            layout.addWidget(frame_group)
            
            # Key frames preview (compact)
            frames_preview_group = QGroupBox("Key Frames Preview")
            frames_preview_layout = QGridLayout()
            frames_preview_layout.setSpacing(3)
            
            self.frame_labels = []
            for i in range(8):
                row = i // 4
                col = i % 4
                frame_label = QLabel(f"F{i+1}")
                frame_label.setFixedSize(60, 45)
                frame_label.setAlignment(Qt.AlignCenter)
                frame_label.setStyleSheet("""
                    QLabel {
                        background-color: #1a1a1a;
                        border: 1px solid #333333;
                        color: #666666;
                        font-size: 9px;
                    }
                """)
                frames_preview_layout.addWidget(frame_label, row, col)
                self.frame_labels.append(frame_label)
            
            frames_preview_group.setLayout(frames_preview_layout)
            layout.addWidget(frames_preview_group)
            
            # Video status
            video_group = QGroupBox("Video Stream")
            video_layout = QVBoxLayout()
            
            self.video_status_label = QLabel("Status: Not active")
            self.video_status_label.setStyleSheet("color: #888888; font-size: 11px;")
            video_layout.addWidget(self.video_status_label)
            
            self.video_name_label = QLabel("Current: None")
            self.video_name_label.setStyleSheet("color: #cccccc; font-size: 10px;")
            video_layout.addWidget(self.video_name_label)
            
            video_group.setLayout(video_layout)
            layout.addWidget(video_group)
            
            layout.addStretch()
            self.setLayout(layout)
        
        def update_operator(self, operator_id: str, signature: Dict[str, Any] = None):
            """Update operator information."""
            self.operator_id_label.setText(f"Operator ID: {operator_id}")
            if signature:
                avg_vel = signature.get('avg_velocity', 0)
                avg_hands = signature.get('avg_num_hands', 0)
                self.signature_label.setText(f"Signature: v={avg_vel:.2f}, hands={avg_hands:.1f}")
        
        def update_frames(self, key_frames: int, ref_frames: int):
            """Update frame extraction status."""
            self.key_frames_label.setText(f"Key Frames: {key_frames}/8")
            self.ref_frames_label.setText(f"Reference Frames: {ref_frames}/6")
        
        def update_video(self, status: str, video_name: str = None):
            """Update video status."""
            self.video_status_label.setText(f"Status: {status}")
            if video_name:
                self.video_name_label.setText(f"Current: {video_name}")


    class DecisionPanel(QGroupBox):
        """Decision layer information panel."""
        
        def __init__(self, parent=None):
            super().__init__("Decision Layer", parent)
            self.init_ui()
        
        def init_ui(self):
            layout = QVBoxLayout()
            layout.setContentsMargins(10, 15, 10, 10)
            
            # Diagnosis result
            result_group = QGroupBox("Diagnosis Result")
            result_layout = QVBoxLayout()
            
            self.decision_label = QLabel("Decision: -")
            self.decision_label.setStyleSheet("color: #ffffff; font-weight: bold; font-size: 14px;")
            self.decision_label.setAlignment(Qt.AlignCenter)
            result_layout.addWidget(self.decision_label)
            
            self.reason_label = QLabel("")
            self.reason_label.setStyleSheet("color: #cccccc; font-size: 10px;")
            self.reason_label.setWordWrap(True)
            result_layout.addWidget(self.reason_label)
            
            result_group.setLayout(result_layout)
            layout.addWidget(result_group)
            
            # Scores
            self.score_widget = ScoreDisplayWidget()
            layout.addWidget(self.score_widget)
            
            # Problem classification
            self.problem_widget = ProblemListWidget()
            layout.addWidget(self.problem_widget)
            
            layout.addStretch()
            self.setLayout(layout)
        
        def update_diagnosis(self, result: DiagnosisResult):
            """Update diagnosis display."""
            # Decision
            decision = result.decision
            if decision == "PASS":
                color = "#00ff00"
            else:
                color = "#ff0000"
            
            self.decision_label.setText(f"Decision: {decision}")
            self.decision_label.setStyleSheet(f"color: {color}; font-weight: bold; font-size: 14px;")
            
            # Reason
            self.reason_label.setText(result.reason)
            
            # Scores
            self.score_widget.update_scores(
                result.safety_score,
                result.spatial_score,
                result.operation_score,
                result.overall_score
            )
            
            # Problem counts
            critical = len(result.critical)
            major = len(result.major)
            minor = len(result.minor)
            negligible = len(result.negligible)
            
            self.problem_widget.update_counts(critical, major, minor, negligible)


    class ExecutionPanel(QGroupBox):
        """Execution layer information panel with comprehensive robot and localization status."""
        
        def __init__(self, parent=None):
            super().__init__("Execution Layer", parent)
            self.init_ui()
        
        def init_ui(self):
            layout = QVBoxLayout()
            layout.setContentsMargins(10, 15, 10, 10)
            layout.setSpacing(8)
            
            # Robot status
            robot_group = QGroupBox("Robot Status")
            robot_layout = QVBoxLayout()
            robot_layout.setSpacing(6)
            
            self.robot_status_label = QLabel("Status: Not connected")
            self.robot_status_label.setStyleSheet("color: #888888; font-size: 11px;")
            robot_layout.addWidget(self.robot_status_label)
            
            self.robot_ip_label = QLabel("IP: -")
            self.robot_ip_label.setStyleSheet("color: #cccccc; font-size: 10px;")
            robot_layout.addWidget(self.robot_ip_label)
            
            self.robot_position_label = QLabel("Position: -")
            self.robot_position_label.setStyleSheet("color: #cccccc; font-size: 10px;")
            robot_layout.addWidget(self.robot_position_label)
            
            self.robot_tcp_label = QLabel("TCP: -")
            self.robot_tcp_label.setStyleSheet("color: #cccccc; font-size: 10px;")
            robot_layout.addWidget(self.robot_tcp_label)
            
            robot_group.setLayout(robot_layout)
            layout.addWidget(robot_group)
            
            # VLM Localization
            vlm_group = QGroupBox("VLM Localization")
            vlm_layout = QVBoxLayout()
            vlm_layout.setSpacing(6)
            
            self.vlm_status_label = QLabel("Status: Not active")
            self.vlm_status_label.setStyleSheet("color: #888888; font-size: 11px;")
            vlm_layout.addWidget(self.vlm_status_label)
            
            self.vlm_inference_label = QLabel("Inference Runs: 3")
            self.vlm_inference_label.setStyleSheet("color: #cccccc; font-size: 10px;")
            vlm_layout.addWidget(self.vlm_inference_label)
            
            self.vlm_confidence_label = QLabel("Confidence: -")
            self.vlm_confidence_label.setStyleSheet("color: #cccccc; font-size: 10px;")
            vlm_layout.addWidget(self.vlm_confidence_label)
            
            vlm_group.setLayout(vlm_layout)
            layout.addWidget(vlm_group)
            
            # Vision Localization
            vision_group = QGroupBox("Vision Localization")
            vision_layout = QVBoxLayout()
            vision_layout.setSpacing(6)
            
            self.vision_status_label = QLabel("Status: Not active")
            self.vision_status_label.setStyleSheet("color: #888888; font-size: 11px;")
            vision_layout.addWidget(self.vision_status_label)
            
            self.vision_coords_label = QLabel("Coordinates: -")
            self.vision_coords_label.setStyleSheet("color: #cccccc; font-size: 10px;")
            vision_layout.addWidget(self.vision_coords_label)
            
            self.vision_method_label = QLabel("Method: -")
            self.vision_method_label.setStyleSheet("color: #cccccc; font-size: 10px;")
            vision_layout.addWidget(self.vision_method_label)
            
            vision_group.setLayout(vision_layout)
            layout.addWidget(vision_group)
            
            # Hand-Eye Calibration
            calib_group = QGroupBox("Hand-Eye Calibration")
            calib_layout = QVBoxLayout()
            calib_layout.setSpacing(6)
            
            self.calib_status_label = QLabel("Status: Not calibrated")
            self.calib_status_label.setStyleSheet("color: #888888; font-size: 11px;")
            calib_layout.addWidget(self.calib_status_label)
            
            self.calib_accuracy_label = QLabel("Accuracy: -")
            self.calib_accuracy_label.setStyleSheet("color: #cccccc; font-size: 10px;")
            calib_layout.addWidget(self.calib_accuracy_label)
            
            self.calib_updates_label = QLabel("Updates: 0")
            self.calib_updates_label.setStyleSheet("color: #cccccc; font-size: 10px;")
            calib_layout.addWidget(self.calib_updates_label)
            
            calib_group.setLayout(calib_layout)
            layout.addWidget(calib_group)
            
            # Magnetic Guidance
            mag_group = QGroupBox("Magnetic Guidance")
            mag_layout = QVBoxLayout()
            mag_layout.setSpacing(6)
            
            self.mag_status_label = QLabel("Status: Disabled")
            self.mag_status_label.setStyleSheet("color: #888888; font-size: 11px;")
            mag_layout.addWidget(self.mag_status_label)
            
            self.mag_force_label = QLabel("Force: 0.0 N")
            self.mag_force_label.setStyleSheet("color: #cccccc; font-size: 10px;")
            mag_layout.addWidget(self.mag_force_label)
            
            mag_group.setLayout(mag_layout)
            layout.addWidget(mag_group)
            
            layout.addStretch()
            self.setLayout(layout)
        
        def update_robot_status(self, status: str, ip: str = None, position: str = None, tcp: str = None):
            """Update robot status."""
            self.robot_status_label.setText(f"Status: {status}")
            if ip:
                self.robot_ip_label.setText(f"IP: {ip}")
            if position:
                self.robot_position_label.setText(f"Position: {position}")
            if tcp:
                self.robot_tcp_label.setText(f"TCP: {tcp}")
        
        def update_vlm_localization(self, status: str, inference_runs: int = None, confidence: float = None):
            """Update VLM localization status."""
            self.vlm_status_label.setText(f"Status: {status}")
            if inference_runs is not None:
                self.vlm_inference_label.setText(f"Inference Runs: {inference_runs}")
            if confidence is not None:
                self.vlm_confidence_label.setText(f"Confidence: {confidence:.2f}")
        
        def update_vision_localization(self, status: str, coords: str = None, method: str = None):
            """Update vision localization status."""
            self.vision_status_label.setText(f"Status: {status}")
            if coords:
                self.vision_coords_label.setText(f"Coordinates: {coords}")
            if method:
                self.vision_method_label.setText(f"Method: {method}")
        
        def update_calibration(self, status: str, accuracy: float = None, updates: int = None):
            """Update hand-eye calibration status."""
            self.calib_status_label.setText(f"Status: {status}")
            if accuracy is not None:
                self.calib_accuracy_label.setText(f"Accuracy: {accuracy:.3f} mm")
            if updates is not None:
                self.calib_updates_label.setText(f"Updates: {updates}")
        
        def update_magnetic_guidance(self, status: str, force: float = None):
            """Update magnetic guidance status."""
            self.mag_status_label.setText(f"Status: {status}")
            if force is not None:
                self.mag_force_label.setText(f"Force: {force:.2f} N")


    class OptimizationPanel(QGroupBox):
        """Optimization layer information panel."""
        
        def __init__(self, parent=None):
            super().__init__("Optimization Layer", parent)
            self.init_ui()
        
        def init_ui(self):
            layout = QVBoxLayout()
            layout.setContentsMargins(10, 15, 10, 10)
            
            # Online Adaptation status
            adapt_group = QGroupBox("Online Adaptation")
            adapt_layout = QVBoxLayout()
            
            self.adapt_enabled_label = QLabel("Enabled: Yes")
            self.adapt_enabled_label.setStyleSheet("color: #00ff00; font-size: 11px;")
            adapt_layout.addWidget(self.adapt_enabled_label)
            
            self.task_count_label = QLabel("Tasks completed: 0/15")
            self.task_count_label.setStyleSheet("color: #ffffff; font-size: 11px;")
            adapt_layout.addWidget(self.task_count_label)
            
            adapt_group.setLayout(adapt_layout)
            layout.addWidget(adapt_group)
            
            # Performance metrics
            perf_group = QGroupBox("Performance Metrics")
            perf_layout = QVBoxLayout()
            
            self.accuracy_label = QLabel("Diagnosis Accuracy: -")
            self.accuracy_label.setStyleSheet("color: #ffffff; font-size: 11px;")
            perf_layout.addWidget(self.accuracy_label)
            
            self.fp_rate_label = QLabel("False Positive Rate: -")
            self.fp_rate_label.setStyleSheet("color: #ffffff; font-size: 11px;")
            perf_layout.addWidget(self.fp_rate_label)
            
            self.fn_rate_label = QLabel("False Negative Rate: -")
            self.fn_rate_label.setStyleSheet("color: #ffffff; font-size: 11px;")
            perf_layout.addWidget(self.fn_rate_label)
            
            perf_group.setLayout(perf_layout)
            layout.addWidget(perf_group)
            
            layout.addStretch()
            self.setLayout(layout)
        
        def update_adaptation(self, enabled: bool, task_count: int, threshold: int = 15):
            """Update Online Adaptation status."""
            status = "Yes" if enabled else "No"
            color = "#00ff00" if enabled else "#888888"
            self.adapt_enabled_label.setText(f"Enabled: {status}")
            self.adapt_enabled_label.setStyleSheet(f"color: {color}; font-size: 11px;")
            self.task_count_label.setText(f"Tasks completed: {task_count}/{threshold}")
        
        def update_metrics(self, accuracy: float = None, fp_rate: float = None, fn_rate: float = None):
            """Update performance metrics."""
            if accuracy is not None:
                self.accuracy_label.setText(f"Diagnosis Accuracy: {accuracy:.1f}%")
            if fp_rate is not None:
                self.fp_rate_label.setText(f"False Positive Rate: {fp_rate:.1f}%")
            if fn_rate is not None:
                self.fn_rate_label.setText(f"False Negative Rate: {fn_rate:.1f}%")


    class SingleVideoStreamWidget(QGroupBox):
        """Single video stream widget with camera selection."""
        
        def __init__(self, title: str, cameras: Dict[str, str], default_camera: str, parent=None):
            super().__init__(title, parent)
            self.cameras = cameras
            self.current_camera = default_camera
            self.init_ui()
        
        def init_ui(self):
            layout = QVBoxLayout()
            layout.setContentsMargins(10, 18, 10, 10)
            layout.setSpacing(8)
            
            # Camera selection
            camera_layout = QHBoxLayout()
            camera_layout.setSpacing(6)
            camera_label = QLabel("Camera Select:")
            camera_label.setStyleSheet("color: #b0b0b0; font-size: 11px; font-weight: normal;")
            camera_layout.addWidget(camera_label)
            self.camera_combo = QComboBox()
            for cam_id, cam_name in self.cameras.items():
                self.camera_combo.addItem(cam_name, cam_id)
            # Set default camera
            for i in range(self.camera_combo.count()):
                if self.camera_combo.itemData(i) == self.current_camera:
                    self.camera_combo.setCurrentIndex(i)
                    break
            self.camera_combo.setStyleSheet("""
                QComboBox {
                    background-color: #2d2d2d;
                    color: #ffffff;
                    border: 1px solid #4a4a4a;
                    border-radius: 4px;
                    padding: 5px 10px;
                    font-size: 11px;
                    min-height: 26px;
                }
                QComboBox:hover {
                    border: 1px solid #5a5a5a;
                    background-color: #353535;
                }
                QComboBox::drop-down {
                    border: none;
                    width: 22px;
                }
                QComboBox::down-arrow {
                    image: none;
                    border-left: 4px solid transparent;
                    border-right: 4px solid transparent;
                    border-top: 5px solid #888888;
                    margin-right: 5px;
                }
                QComboBox QAbstractItemView {
                    background-color: #2d2d2d;
                    color: #ffffff;
                    border: 1px solid #4a4a4a;
                    selection-background-color: #0066cc;
                    selection-color: #ffffff;
                    padding: 3px;
                }
            """)
            camera_layout.addWidget(self.camera_combo)
            camera_layout.addStretch()
            layout.addLayout(camera_layout)
            
            # Video display
            self.video_label = QLabel("Video stream will be displayed here")
            self.video_label.setAlignment(Qt.AlignCenter)
            self.video_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            self.video_label.setMinimumHeight(250)
            self.video_label.setStyleSheet("""
                QLabel {
                    background-color: #0a0a0a;
                    border: 2px solid #3a3a3a;
                    border-radius: 6px;
                    color: #666666;
                    font-size: 13px;
                    font-weight: normal;
                }
            """)
            layout.addWidget(self.video_label, 1)
            
            # Camera info
            self.camera_info_label = QLabel(f"Current: {self.cameras.get(self.current_camera, 'Unknown')}")
            self.camera_info_label.setStyleSheet("color: #888888; font-size: 10px;")
            self.camera_info_label.setAlignment(Qt.AlignCenter)
            layout.addWidget(self.camera_info_label)
            
            self.setLayout(layout)
        
        def get_current_camera(self) -> str:
            """Get currently selected camera ID."""
            return self.camera_combo.currentData()
        
        def update_camera_info(self):
            """Update camera info display."""
            cam_id = self.get_current_camera()
            self.camera_info_label.setText(f"Current: {self.cameras.get(cam_id, cam_id)}")


    class VideoStreamWidget(QWidget):
        """Video stream widget with three video streams."""
        
        def __init__(self, parent=None):
            super().__init__(parent)
            self.init_ui()
        
        def init_ui(self):
            layout = QHBoxLayout()
            layout.setContentsMargins(8, 8, 8, 8)
            layout.setSpacing(8)
            
            # Operator 1 video stream (left cameras)
            op1_cameras = {
                "camera_infront_left": "Front Left",
                "camera_top_left": "Top Left"
            }
            self.op1_widget = SingleVideoStreamWidget(
                "Operator 1",
                op1_cameras,
                "camera_infront_left"
            )
            layout.addWidget(self.op1_widget, 1)  # Equal width
            
            # Operator 2 video stream (right cameras)
            op2_cameras = {
                "camera_infront_right": "Front Right",
                "camera_top_right": "Top Right"
            }
            self.op2_widget = SingleVideoStreamWidget(
                "Operator 2",
                op2_cameras,
                "camera_infront_right"
            )
            layout.addWidget(self.op2_widget, 1)  # Equal width
            
            # Mobile camera video stream
            mobile_cameras = {
                "camera_robot": "Robot End-Effector"
            }
            self.mobile_widget = SingleVideoStreamWidget(
                "Mobile Camera",
                mobile_cameras,
                "camera_robot"
            )
            layout.addWidget(self.mobile_widget, 1)  # Equal width
            
            self.setLayout(layout)
        
        def get_current_cameras(self) -> Dict[str, str]:
            """Get currently selected cameras for all streams."""
            return {
                "operator1": self.op1_widget.get_current_camera(),
                "operator2": self.op2_widget.get_current_camera(),
                "mobile": self.mobile_widget.get_current_camera()
            }


    class DiagnosisHistoryWidget(QWidget):
        """Widget for displaying diagnosis history."""
        
        def __init__(self, parent=None):
            super().__init__(parent)
            self.init_ui()
        
        def init_ui(self):
            layout = QVBoxLayout()
            layout.setContentsMargins(5, 5, 5, 5)
            
            # Title
            title = QLabel("Recent Diagnosis History")
            title.setStyleSheet("color: #ffffff; font-weight: bold; font-size: 12px;")
            layout.addWidget(title)
            
            # Table
            self.table = QTableWidget()
            self.table.setColumnCount(5)
            self.table.setHorizontalHeaderLabels(["Time", "Video", "Decision", "Score", "Issues"])
            self.table.horizontalHeader().setStyleSheet("color: #ffffff; background-color: #2a2a2a;")
            self.table.setStyleSheet("""
                QTableWidget {
                    background-color: #1a1a1a;
                    color: #ffffff;
                    border: 1px solid #333333;
                    gridline-color: #333333;
                }
                QTableWidget::item {
                    padding: 5px;
                }
                QTableWidget::item:selected {
                    background-color: #0066cc;
                }
            """)
            self.table.setColumnWidth(0, 120)
            self.table.setColumnWidth(1, 100)
            self.table.setColumnWidth(2, 70)
            self.table.setColumnWidth(3, 70)
            self.table.setColumnWidth(4, 70)
            layout.addWidget(self.table)
            
            self.setLayout(layout)
        
        def add_diagnosis(self, result: DiagnosisResult):
            """Add a diagnosis result to history."""
            row = self.table.rowCount()
            self.table.insertRow(row)
            
            # Time
            time_str = result.timestamp.split('T')[1].split('.')[0] if 'T' in result.timestamp else result.timestamp
            self.table.setItem(row, 0, QTableWidgetItem(time_str))
            
            # Video name
            self.table.setItem(row, 1, QTableWidgetItem(result.video_name))
            
            # Decision
            decision_item = QTableWidgetItem(result.decision)
            if result.decision == "PASS":
                decision_item.setForeground(QColor("#00ff00"))
            else:
                decision_item.setForeground(QColor("#ff0000"))
            self.table.setItem(row, 2, decision_item)
            
            # Score
            self.table.setItem(row, 3, QTableWidgetItem(f"{result.overall_score:.1f}%"))
            
            # Issues
            issues = len(result.critical) + len(result.major)
            self.table.setItem(row, 4, QTableWidgetItem(str(issues)))
            
            # Scroll to bottom
            self.table.scrollToBottom()


    class SystemGUI(QMainWindow):
        """
        Main GUI window for the human-robot collaborative assembly system.
        
        Provides comprehensive monitoring and control interface for all system layers.
        """
        
        def __init__(self, config=None):
            super().__init__()
            
            self.config = config
            if self.config is None and get_config:
                try:
                    self.config = get_config()
                except Exception:
                    self.config = None
            
            # Initialize logger
            self.logger = None
            if Logger:
                try:
                    self.logger = Logger(__name__)
                except Exception:
                    pass
            
            # Initialize decision core
            self.decision_core = None
            if DecisionCore:
                try:
                    self.decision_core = DecisionCore(self.config)
                except Exception:
                    pass
            
            self.init_ui()
            self.load_config()
            self.connect_signals()
            
            # Update timer
            self.update_timer = QTimer()
            self.update_timer.timeout.connect(self.update_display)
            self.update_timer.start(1000)  # Update every second
        
        def init_ui(self):
            """Initialize UI components."""
            self.setWindowTitle("Human-Robot Collaborative Assembly System - Control Panel")
            # Use minimum size instead of fixed size for better adaptability
            self.setMinimumSize(1800, 1000)
            
            # Apply dark theme
            self.apply_dark_theme()
            
            # Central widget
            central_widget = QWidget()
            self.setCentralWidget(central_widget)
            
            # Main layout
            main_layout = QVBoxLayout()
            main_layout.setContentsMargins(8, 8, 8, 8)
            main_layout.setSpacing(8)
            
            # Remove top status bar to save space
            
            # Main content area - vertical splitter (top: video+log, bottom: layers)
            main_splitter = QSplitter(Qt.Vertical)
            
            # Top area - horizontal splitter (left: video, right: log)
            top_splitter = QSplitter(Qt.Horizontal)
            
            # Left: Video stream
            video_area = QWidget()
            video_layout = QVBoxLayout()
            video_layout.setContentsMargins(8, 8, 8, 8)
            self.video_widget = VideoStreamWidget()
            video_layout.addWidget(self.video_widget)
            video_area.setLayout(video_layout)
            top_splitter.addWidget(video_area)
            
            # Right: System log
            log_area = QWidget()
            log_layout = QVBoxLayout()
            log_layout.setContentsMargins(8, 8, 8, 8)
            
            log_group = QGroupBox("System Log")
            log_group_layout = QVBoxLayout()
            log_group_layout.setContentsMargins(8, 15, 8, 8)
            
            self.log_text = QTextEdit()
            self.log_text.setReadOnly(True)
            self.log_text.setStyleSheet("""
                QTextEdit {
                    background-color: #0d0d0d;
                    color: #00ff88;
                    border: 1px solid #333333;
                    border-radius: 4px;
                    font-family: 'Consolas', 'Monaco', 'Courier New', monospace;
                    font-size: 11px;
                    padding: 5px;
                }
            """)
            log_group_layout.addWidget(self.log_text)
            log_group.setLayout(log_group_layout)
            log_layout.addWidget(log_group)
            
            log_area.setLayout(log_layout)
            top_splitter.addWidget(log_area)
            
            # Set top splitter proportions (75% video, 25% log - log width reduced by half)
            top_splitter.setSizes([750, 250])
            main_splitter.addWidget(top_splitter)
            
            # Bottom area - horizontal layout for five layers
            bottom_area = QWidget()
            bottom_layout = QHBoxLayout()
            bottom_layout.setContentsMargins(8, 8, 8, 8)
            bottom_layout.setSpacing(8)
            
            # Five layer panels in horizontal layout with equal widths for four layers
            self.control_panel = ControlPanel(config=self.config)
            bottom_layout.addWidget(self.control_panel)
            
            # Perception, Decision, Execution, and Optimization layers with equal width
            self.perception_panel = PerceptionPanel()
            bottom_layout.addWidget(self.perception_panel, 1)  # Equal width
            
            self.decision_panel = DecisionPanel()
            bottom_layout.addWidget(self.decision_panel, 1)  # Equal width
            
            self.execution_panel = ExecutionPanel()
            bottom_layout.addWidget(self.execution_panel, 1)  # Equal width
            
            self.optimization_panel = OptimizationPanel()
            bottom_layout.addWidget(self.optimization_panel, 1)  # Equal width
            
            bottom_area.setLayout(bottom_layout)
            main_splitter.addWidget(bottom_area)
            
            # Set main splitter proportions (70% top, 30% bottom)
            main_splitter.setSizes([700, 300])
            main_layout.addWidget(main_splitter)
            
            # Bottom status bar with time display
            self.statusBar().setStyleSheet("""
                QStatusBar {
                    background-color: #1a1a1a;
                    color: #ffffff;
                    border-top: 1px solid #333333;
                    padding: 4px;
                }
            """)
            self.statusBar().showMessage("System initialized")
            
            # Add time label to status bar
            self.time_label = QLabel()
            self.time_label.setStyleSheet("color: #888888; font-size: 10px; padding-left: 10px;")
            self.statusBar().addPermanentWidget(self.time_label)
            
            # Update time every second
            self.time_timer = QTimer()
            self.time_timer.timeout.connect(self.update_time_display)
            self.time_timer.start(1000)
            self.update_time_display()
            
            central_widget.setLayout(main_layout)
        
        def connect_signals(self):
            """Connect signal handlers for interactive controls."""
            # Control panel signals
            self.control_panel.mode_combo.currentTextChanged.connect(self.on_mode_changed)
            self.control_panel.diag_combo.currentTextChanged.connect(self.on_diag_mode_changed)
            self.control_panel.adapt_checkbox.toggled.connect(self.on_adaptation_toggled)
            self.control_panel.start_btn.clicked.connect(self.on_start_system)
            self.control_panel.stop_btn.clicked.connect(self.on_stop_system)
            self.control_panel.refresh_btn.clicked.connect(self.on_refresh_data)
            
            # Camera selection for all three video streams
            self.video_widget.op1_widget.camera_combo.currentIndexChanged.connect(self.on_camera_changed)
            self.video_widget.op2_widget.camera_combo.currentIndexChanged.connect(self.on_camera_changed)
            self.video_widget.mobile_widget.camera_combo.currentIndexChanged.connect(self.on_camera_changed)
        
        def on_mode_changed(self, mode: str):
            """Handle system mode change."""
            if self.config:
                self.config.update("system.mode", mode, "system")
            self.add_log(f"System mode changed to: {mode}", "INFO")
        
        def on_diag_mode_changed(self, mode: str):
            """Handle diagnosis mode change."""
            if self.config:
                self.config.update("diagnosis.mode", mode, "system")
            self.add_log(f"Diagnosis mode changed to: {mode}", "INFO")
        
        def on_adaptation_toggled(self, enabled: bool):
            """Handle Online Adaptation toggle."""
            if self.config:
                self.config.update("online_adaptation.enabled", enabled, "system")
            self.optimization_panel.update_adaptation(enabled, 0, 15)
            self.add_log(f"Online Adaptation {'enabled' if enabled else 'disabled'}", "INFO")
        
        def on_start_system(self):
            """Handle start system button."""
            self.statusBar().showMessage("System running")
            self.add_log("System started", "INFO")
        
        def on_stop_system(self):
            """Handle stop system button."""
            self.statusBar().showMessage("System stopped")
            self.add_log("System stopped", "WARNING")
        
        def on_refresh_data(self):
            """Handle refresh data button."""
            self.update_display()
            self.add_log("Data refreshed", "INFO")
        
        def on_camera_changed(self):
            """Handle camera selection change."""
            cameras = self.video_widget.get_current_cameras()
            # Update camera info for all streams
            self.video_widget.op1_widget.update_camera_info()
            self.video_widget.op2_widget.update_camera_info()
            self.video_widget.mobile_widget.update_camera_info()
            # Log the change
            sender = self.sender()
            if sender == self.video_widget.op1_widget.camera_combo:
                cam_id = cameras["operator1"]
                self.add_log(f"Operator 1 camera switched to: {cam_id}", "INFO")
            elif sender == self.video_widget.op2_widget.camera_combo:
                cam_id = cameras["operator2"]
                self.add_log(f"Operator 2 camera switched to: {cam_id}", "INFO")
            elif sender == self.video_widget.mobile_widget.camera_combo:
                cam_id = cameras["mobile"]
                self.add_log(f"Mobile camera switched to: {cam_id}", "INFO")
        
        def apply_dark_theme(self):
            """Apply dark theme to the application."""
            palette = QPalette()
            palette.setColor(QPalette.Window, QColor(20, 20, 22))
            palette.setColor(QPalette.WindowText, QColor(240, 240, 240))
            palette.setColor(QPalette.Base, QColor(28, 28, 30))
            palette.setColor(QPalette.AlternateBase, QColor(35, 35, 38))
            palette.setColor(QPalette.ToolTipBase, QColor(45, 45, 48))
            palette.setColor(QPalette.ToolTipText, QColor(240, 240, 240))
            palette.setColor(QPalette.Text, QColor(240, 240, 240))
            palette.setColor(QPalette.Button, QColor(45, 45, 48))
            palette.setColor(QPalette.ButtonText, QColor(240, 240, 240))
            palette.setColor(QPalette.BrightText, QColor(255, 80, 80))
            palette.setColor(QPalette.Link, QColor(0, 170, 255))
            palette.setColor(QPalette.Highlight, QColor(0, 102, 204))
            palette.setColor(QPalette.HighlightedText, QColor(255, 255, 255))
            
            self.setPalette(palette)
            
            # Enhanced style sheet for group boxes and overall theme
            self.setStyleSheet("""
                QGroupBox {
                    font-weight: bold;
                    font-size: 13px;
                    border: 2px solid #3a3a3d;
                    border-radius: 6px;
                    margin-top: 12px;
                    padding-top: 14px;
                    color: #e0e0e0;
                    background-color: #252528;
                }
                QGroupBox::title {
                    subcontrol-origin: margin;
                    left: 12px;
                    padding: 0 6px;
                    color: #ffffff;
                }
                QLabel {
                    color: #d0d0d0;
                }
            """)
        
        def update_time_display(self):
            """Update time display in status bar."""
            current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self.time_label.setText(current_time)
        
        def load_config(self):
            """Load configuration and update display."""
            if not self.config:
                return
            
            # System mode
            mode = self.config.get("system.mode", "offline_test")
            if hasattr(self.control_panel, 'mode_combo'):
                index = self.control_panel.mode_combo.findText(mode)
                if index >= 0:
                    self.control_panel.mode_combo.setCurrentIndex(index)
            
            # Diagnosis mode
            diag_mode = self.config.get("diagnosis.mode", "observation")
            if hasattr(self.control_panel, 'diag_combo'):
                index = self.control_panel.diag_combo.findText(diag_mode)
                if index >= 0:
                    self.control_panel.diag_combo.setCurrentIndex(index)
            
            # Online Adaptation
            adapt_enabled = self.config.get("online_adaptation.enabled", True)
            task_threshold = self.config.get("online_adaptation.task_threshold", 15)
            if hasattr(self.control_panel, 'adapt_checkbox'):
                self.control_panel.adapt_checkbox.setChecked(adapt_enabled)
            self.optimization_panel.update_adaptation(adapt_enabled, 0, task_threshold)
            
            # Add log message
            self.add_log("System configuration loaded", "INFO")
        
        def update_display(self):
            """Update display with latest information."""
            # Load latest diagnosis results
            if self.config:
                try:
                    results_path = self.config.get_path("paths.decision.diagnosis_results")
                    if os.path.exists(results_path):
                        # Get latest result file
                        result_files = sorted(
                            [f for f in os.listdir(results_path) if f.endswith('.json')],
                            reverse=True
                        )
                        if result_files:
                            latest_file = os.path.join(results_path, result_files[0])
                            with open(latest_file, 'r', encoding='utf-8') as f:
                                result_data = json.load(f)
                            
                            # Create DiagnosisResult object
                            if DiagnosisResult:
                                # Import Difference class if available
                                Difference = None
                                try:
                                    import importlib
                                    _dec_core_module = importlib.import_module('Layer2STD_core')
                                    Difference = _dec_core_module.Difference
                                except ImportError:
                                    Difference = None
                                
                                result = DiagnosisResult(
                                    video_name=result_data.get('video_name', 'Unknown'),
                                    timestamp=result_data.get('timestamp', ''),
                                    safety_score=result_data.get('scores', {}).get('safety', 0),
                                    spatial_score=result_data.get('scores', {}).get('spatial', 0),
                                    operation_score=result_data.get('scores', {}).get('operation', 0),
                                    overall_score=result_data.get('scores', {}).get('overall', 0),
                                    decision=result_data.get('decision', {}).get('result', ''),
                                    reason=result_data.get('decision', {}).get('reason', '')
                                )
                                
                                # Parse differences
                                if Difference:
                                    differences_data = result_data.get('differences', {})
                                    for diff in differences_data.get('critical', []):
                                        result.differences.append(Difference(
                                            description=diff.get('description', ''),
                                            is_problem=True,
                                            severity='CRITICAL',
                                            category=diff.get('category', '')
                                        ))
                                    for diff in differences_data.get('major', []):
                                        result.differences.append(Difference(
                                            description=diff.get('description', ''),
                                            is_problem=True,
                                            severity='MAJOR',
                                            category=diff.get('category', '')
                                        ))
                                    for diff in differences_data.get('minor', []):
                                        result.differences.append(Difference(
                                            description=diff.get('description', ''),
                                            is_problem=True,
                                            severity='MINOR',
                                            category=diff.get('category', '')
                                        ))
                                    for diff in differences_data.get('negligible', []):
                                        result.differences.append(Difference(
                                            description=diff.get('description', ''),
                                            is_problem=False,
                                            severity='NEGLIGIBLE',
                                            category=diff.get('category', '')
                                        ))
                                
                                # Update decision panel
                                self.decision_panel.update_diagnosis(result)
                except Exception as e:
                    if self.logger:
                        self.logger.error(f"Failed to update diagnosis display: {e}")
        
        def add_log(self, message: str, level: str = "INFO"):
            """Add message to log display."""
            timestamp = datetime.now().strftime("%H:%M:%S")
            color_map = {
                "INFO": "#00ff00",
                "WARNING": "#ffaa00",
                "ERROR": "#ff0000",
                "DEBUG": "#888888"
            }
            color = color_map.get(level, "#ffffff")
            
            formatted_message = f'<span style="color: {color}">[{timestamp}] [{level}] {message}</span>'
            self.log_text.append(formatted_message)
            
            # Auto-scroll to bottom
            scrollbar = self.log_text.verticalScrollBar()
            scrollbar.setValue(scrollbar.maximum())
        
        def closeEvent(self, event):
            """Handle window close event."""
            self.add_log("System shutdown initiated", "INFO")
            event.accept()


def main():
    """Main function to launch GUI."""
    if not PYQT5_AVAILABLE:
        print("Error: PyQt5 is required for GUI. Install with: pip install PyQt5")
        return
    
    app = QApplication(sys.argv)
    
    # Set application style
    app.setStyle('Fusion')
    
    # Initialize config
    config = None
    if get_config:
        try:
            config = get_config()
        except Exception:
            print("Warning: Failed to load configuration")
    
    # Create and show GUI
    gui = SystemGUI(config)
    gui.show()
    
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
