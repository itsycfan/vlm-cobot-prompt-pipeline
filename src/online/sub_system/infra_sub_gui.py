"""
Infrastructure Layer - Sub System GUI Module.

Camera display GUI for the human-robot collaborative assembly system.
Displays four cameras in a 2x2 grid layout:
- Operator 1: camera_infront_left (Left), camera_top_left (Right)
- Operator 2: camera_infront_right (Left), camera_top_right (Right)

Features:
- Four-camera grid display (2x2 layout)
- Simple control buttons
- System log display
- Professional dark theme
"""

import sys
import os
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any, List

# Ensure local imports work when run as a script
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Check PyQt5 availability first
try:
    from PyQt5.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
        QLabel, QPushButton, QTextEdit, QGroupBox, QGridLayout,
        QSizePolicy, QSplitter, QComboBox
    )
    from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal, QSize
    from PyQt5.QtGui import (
        QFont, QColor, QPalette, QPixmap, QImage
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
    class QGridLayout: pass
    class QSplitter: pass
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

# Check OpenCV availability
try:
    import cv2
    OPENCV_AVAILABLE = True
except ImportError:
    OPENCV_AVAILABLE = False
    print("Warning: OpenCV not available. Camera functionality will not work. Install with: pip install opencv-python")


if PYQT5_AVAILABLE:
    class CameraWorker(QThread):
        """Camera capture worker thread to avoid GUI blocking."""
        frame_ready = pyqtSignal(str, QImage)  # camera_id, image
        error_signal = pyqtSignal(str, str)  # camera_id, error_message
        
        def __init__(self, camera_id: str, camera_index: int, parent=None):
            super().__init__(parent)
            self.camera_id = camera_id
            self.camera_index = camera_index
            self.running = False
            self.cap = None
        
        def run(self):
            """Open camera and capture frames."""
            if not OPENCV_AVAILABLE:
                self.error_signal.emit(self.camera_id, "OpenCV not available")
                return
            
            try:
                # Try different backends for better compatibility (cross-platform)
                import platform
                system = platform.system()
                
                if system == "Windows":
                    backends = [
                        (cv2.CAP_DSHOW, "DirectShow"),
                        (cv2.CAP_MSMF, "Media Foundation"),
                        (cv2.CAP_ANY, "Any")
                    ]
                elif system == "Darwin":  # macOS
                    backends = [
                        (cv2.CAP_AVFOUNDATION, "AVFoundation"),
                        (cv2.CAP_ANY, "Any")
                    ]
                else:  # Linux and others
                    backends = [
                        (cv2.CAP_V4L2, "V4L2"),
                        (cv2.CAP_ANY, "Any")
                    ]
                
                for backend_id, backend_name in backends:
                    try:
                        self.cap = cv2.VideoCapture(self.camera_index, backend_id)
                        if self.cap.isOpened():
                            # Set resolution
                            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                            break
                    except Exception:
                        continue
                
                if self.cap is None or not self.cap.isOpened():
                    self.error_signal.emit(self.camera_id, f"Failed to open camera index {self.camera_index}")
                    return
                
                self.running = True
                while self.running:
                    try:
                        ret, frame = self.cap.read()
                        if ret and frame is not None:
                            # Convert BGR to RGB
                            rgb_image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            h, w, ch = rgb_image.shape
                            bytes_per_line = ch * w
                            
                            # Create QImage
                            q_img = QImage(rgb_image.data, w, h, bytes_per_line, QImage.Format_RGB888)
                            self.frame_ready.emit(self.camera_id, q_img.copy())
                        else:
                            self.error_signal.emit(self.camera_id, "Failed to read frame")
                            break
                    except Exception as e:
                        self.error_signal.emit(self.camera_id, str(e))
                        break
                    
                    # Small delay to reduce CPU load (approximately 30 FPS)
                    self.msleep(33)
                    
            except Exception as e:
                self.error_signal.emit(self.camera_id, f"Camera thread error: {str(e)}")
            finally:
                if self.cap is not None:
                    self.cap.release()
        
        def stop(self):
            """Stop camera capture."""
            self.running = False
            self.wait()


    class SingleCameraWidget(QWidget):
        """Single camera display widget."""
        
        def __init__(self, camera_id: str, camera_name: str, parent=None):
            super().__init__(parent)
            self.camera_id = camera_id
            self.camera_name = camera_name
            self.camera_worker = None
            self.camera_index = None
            self.aspect_ratio = 16.0 / 9.0  # Width to height ratio (width > height)
            self.init_ui()
        
        def resizeEvent(self, event):
            """Maintain fixed aspect ratio on resize - width should be larger than height."""
            super().resizeEvent(event)
            # Calculate height based on available width to maintain 16:9 aspect ratio
            if hasattr(self, 'video_label') and self.video_label:
                # Get available width (accounting for margins)
                available_width = self.width() - 10  # Subtract margins
                if available_width > 0:
                    # Calculate height to maintain aspect ratio (width > height)
                    height = int(available_width / self.aspect_ratio)
                    # Ensure height doesn't exceed maximum
                    height = min(height, 480)
                    # Set fixed height to prevent size changes
                    self.video_label.setFixedHeight(height)
        
        def init_ui(self):
            layout = QVBoxLayout()
            layout.setContentsMargins(5, 5, 5, 5)
            layout.setSpacing(4)
            
            # Camera name label
            name_label = QLabel(self.camera_name)
            name_label.setStyleSheet("""
                QLabel {
                    color: #ffffff;
                    font-weight: bold;
                    font-size: 12px;
                    background-color: #2a2a2a;
                    padding: 4px;
                    border-radius: 3px;
                }
            """)
            name_label.setAlignment(Qt.AlignCenter)
            layout.addWidget(name_label)
            
            # Video display - fixed aspect ratio (width > height, e.g., 16:9)
            self.video_label = QLabel("No video feed")
            self.video_label.setAlignment(Qt.AlignCenter)
            # Set size policy: expand horizontally, fixed vertically to maintain aspect ratio
            self.video_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            # Set fixed aspect ratio: width should be larger than height (16:9 ratio)
            # Initial size with proper aspect ratio
            self.video_label.setMinimumSize(640, 360)  # 16:9 aspect ratio (width > height)
            self.video_label.setMaximumHeight(480)  # Limit max height to maintain aspect
            # Don't let the label resize based on content
            self.video_label.setScaledContents(False)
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
            
            # Camera status
            self.status_label = QLabel("Status: Disconnected")
            self.status_label.setStyleSheet("color: #888888; font-size: 10px;")
            self.status_label.setAlignment(Qt.AlignCenter)
            layout.addWidget(self.status_label)
            
            self.setLayout(layout)
        
        def update_frame(self, image: QImage = None):
            """Update camera frame display with fixed size."""
            if image is not None:
                # Get current label size (fixed size)
                label_size = self.video_label.size()
                # Scale image to fit label while maintaining aspect ratio
                pixmap = QPixmap.fromImage(image)
                scaled_pixmap = pixmap.scaled(
                    label_size,
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation
                )
                # Set pixmap - this won't change the label size
                self.video_label.setPixmap(scaled_pixmap)
            else:
                self.video_label.setText("No video feed")
                self.video_label.setPixmap(QPixmap())
        
        def update_status(self, status: str, color: str = "#888888"):
            """Update camera status."""
            self.status_label.setText(f"Status: {status}")
            self.status_label.setStyleSheet(f"color: {color}; font-size: 10px;")
        
        def start_camera(self, camera_index: int):
            """Start camera capture with given index."""
            if self.camera_worker is not None and self.camera_worker.isRunning():
                self.stop_camera()
            
            self.camera_index = camera_index
            self.camera_worker = CameraWorker(self.camera_id, camera_index)
            self.camera_worker.frame_ready.connect(self.on_frame_received)
            self.camera_worker.error_signal.connect(self.handle_camera_error)
            self.camera_worker.start()
            self.update_status("Connecting...", "#ffaa00")
        
        def stop_camera(self):
            """Stop camera capture."""
            if self.camera_worker is not None:
                self.camera_worker.stop()
                self.camera_worker = None
            self.update_frame(None)
            self.update_status("Disconnected", "#888888")
        
        def handle_camera_error(self, camera_id: str, error_msg: str):
            """Handle camera error."""
            if camera_id == self.camera_id:
                self.update_status(f"Error: {error_msg}", "#ff0000")
                self.update_frame(None)
        
        def on_frame_received(self, camera_id: str, image: QImage):
            """Handle frame received from camera worker."""
            if camera_id == self.camera_id:
                self.update_frame(image)
                # Update status to connected on first successful frame
                if self.status_label.text() == "Status: Connecting...":
                    self.update_status("Connected", "#00ff00")


    class OperatorWidget(QWidget):
        """Single operator camera display widget with left/right selection."""
        
        def __init__(self, operator_id: str, operator_name: str, left_camera_id: str, right_camera_id: str, parent=None):
            super().__init__(parent)
            self.operator_id = operator_id
            self.operator_name = operator_name
            self.left_camera_id = left_camera_id
            self.right_camera_id = right_camera_id
            self.current_camera_id = None
            self.camera_widget = None
            self.camera_indices = {}  # camera_id -> camera_index mapping
            self.init_ui()
        
        def init_ui(self):
            # Main horizontal layout: left (camera) + right (info panel)
            main_layout = QHBoxLayout()
            main_layout.setContentsMargins(8, 8, 8, 8)
            main_layout.setSpacing(12)
            
            # Left: Camera display widget
            self.camera_widget = SingleCameraWidget("", self.operator_name)
            main_layout.addWidget(self.camera_widget, 2)  # Camera takes 2/3 of space
            
            # Right: Info panel (operator name, status, camera selection)
            info_panel = QWidget()
            info_layout = QVBoxLayout()
            info_layout.setContentsMargins(12, 12, 12, 12)
            info_layout.setSpacing(12)
            
            # Operator name label
            name_label = QLabel(self.operator_name)
            name_label.setStyleSheet("""
                QLabel {
                    color: #ffffff;
                    font-weight: bold;
                    font-size: 16px;
                    background-color: #2a2a2a;
                    padding: 10px;
                    border-radius: 4px;
                }
            """)
            name_label.setAlignment(Qt.AlignCenter)
            info_layout.addWidget(name_label)
            
            # Camera status display (from camera widget)
            status_group = QGroupBox("Status")
            status_group_layout = QVBoxLayout()
            status_group_layout.setContentsMargins(8, 15, 8, 8)
            
            # We'll update this from camera_widget.status_label
            self.status_display = QLabel("Disconnected")
            self.status_display.setStyleSheet("""
                QLabel {
                    color: #888888;
                    font-size: 12px;
                    padding: 8px;
                    background-color: #1a1a1a;
                    border-radius: 4px;
                }
            """)
            self.status_display.setAlignment(Qt.AlignCenter)
            status_group_layout.addWidget(self.status_display)
            status_group.setLayout(status_group_layout)
            info_layout.addWidget(status_group)
            
            # Camera selection combo box
            selection_group = QGroupBox("Camera Selection")
            selection_group_layout = QVBoxLayout()
            selection_group_layout.setContentsMargins(8, 15, 8, 8)
            
            self.camera_combo = QComboBox()
            self.camera_combo.addItem("Left", self.left_camera_id)
            self.camera_combo.addItem("Right", self.right_camera_id)
            self.camera_combo.setStyleSheet("""
                QComboBox {
                    background-color: #2a2a2a;
                    color: #ffffff;
                    border: 1px solid #444444;
                    border-radius: 4px;
                    padding: 8px;
                    font-size: 12px;
                    min-height: 30px;
                }
                QComboBox:hover {
                    border: 1px solid #555555;
                }
                QComboBox::drop-down {
                    border: none;
                    width: 25px;
                }
                QComboBox QAbstractItemView {
                    background-color: #2a2a2a;
                    color: #ffffff;
                    selection-background-color: #0066cc;
                    border: 1px solid #444444;
                }
            """)
            self.camera_combo.currentIndexChanged.connect(self.on_camera_selection_changed)
            selection_group_layout.addWidget(self.camera_combo)
            selection_group.setLayout(selection_group_layout)
            info_layout.addWidget(selection_group)
            
            info_layout.addStretch()
            info_panel.setLayout(info_layout)
            info_panel.setMinimumWidth(200)  # Ensure info panel has minimum width
            info_panel.setMaximumWidth(250)  # Limit max width
            main_layout.addWidget(info_panel, 1)  # Info panel takes 1/3 of space
            
            self.setLayout(main_layout)
        
        def on_camera_selection_changed(self, index):
            """Handle camera selection change."""
            camera_id = self.camera_combo.itemData(index)
            self.switch_camera(camera_id)
        
        def set_camera_indices(self, camera_indices: Dict[str, int]):
            """Set camera index mapping."""
            self.camera_indices = camera_indices
        
        def switch_camera(self, camera_id: str):
            """Switch to a different camera."""
            if camera_id == self.current_camera_id:
                return
            
            # Stop current camera
            if self.current_camera_id:
                self.camera_widget.stop_camera()
            
            # Start new camera
            self.current_camera_id = camera_id
            if camera_id in self.camera_indices:
                camera_index = self.camera_indices[camera_id]
                # Update camera widget ID and name
                self.camera_widget.camera_id = camera_id
                camera_name = "Left" if camera_id == self.left_camera_id else "Right"
                self.camera_widget.camera_name = f"{self.operator_name} - {camera_name}"
                # Update name label
                if hasattr(self.camera_widget, 'name_label'):
                    self.camera_widget.name_label.setText(self.camera_widget.camera_name)
                self.camera_widget.start_camera(camera_index)
                # Update status display
                if hasattr(self, 'status_display'):
                    self.status_display.setText("Connecting...")
                    self.status_display.setStyleSheet("""
                        QLabel {
                            color: #ffaa00;
                            font-size: 12px;
                            padding: 8px;
                            background-color: #1a1a1a;
                            border-radius: 4px;
                        }
                    """)
            else:
                self.camera_widget.update_status("Camera not available", "#ff0000")
                if hasattr(self, 'status_display'):
                    self.status_display.setText("Camera not available")
                    self.status_display.setStyleSheet("""
                        QLabel {
                            color: #ff0000;
                            font-size: 12px;
                            padding: 8px;
                            background-color: #1a1a1a;
                            border-radius: 4px;
                        }
                    """)
        
        def start_default_camera(self):
            """Start default camera (left)."""
            if self.left_camera_id in self.camera_indices:
                self.camera_combo.setCurrentIndex(0)  # Select Left
                self.switch_camera(self.left_camera_id)
        
        def stop_camera(self):
            """Stop camera capture."""
            if self.camera_widget:
                self.camera_widget.stop_camera()
            self.current_camera_id = None
        
        def update_camera_frame(self, camera_id: str, image: QImage = None):
            """Update frame for current camera."""
            if camera_id == self.current_camera_id and self.camera_widget:
                self.camera_widget.update_frame(image)
        
        def update_camera_status(self, camera_id: str, status: str, color: str = "#888888"):
            """Update status for current camera."""
            if camera_id == self.current_camera_id and self.camera_widget:
                self.camera_widget.update_status(status, color)
                # Also update status display in info panel
                if hasattr(self, 'status_display'):
                    self.status_display.setText(status)
                    self.status_display.setStyleSheet(f"""
                        QLabel {{
                            color: {color};
                            font-size: 12px;
                            padding: 8px;
                            background-color: #1a1a1a;
                            border-radius: 4px;
                        }}
                    """)


    class OperatorGridWidget(QWidget):
        """Two-operator display widget with camera selection."""
        
        def __init__(self, parent=None):
            super().__init__(parent)
            self.operator_widgets = {}
            self.init_ui()
        
        def init_ui(self):
            # Vertical layout: Operator 1 on top, Operator 2 below
            layout = QVBoxLayout()
            layout.setContentsMargins(8, 8, 8, 8)
            layout.setSpacing(12)
            
            # Operator 1
            operator1 = OperatorWidget(
                "operator_1",
                "Operator 1",
                "camera_top_left",
                "camera_infront_right"
            )
            layout.addWidget(operator1, 1)
            self.operator_widgets["operator_1"] = operator1
            
            # Operator 2
            operator2 = OperatorWidget(
                "operator_2",
                "Operator 2",
                "camera_infront_left",
                "camera_top_right"
            )
            layout.addWidget(operator2, 1)
            self.operator_widgets["operator_2"] = operator2
            
            self.setLayout(layout)
        
        def set_camera_indices(self, camera_indices: Dict[str, int]):
            """Set camera index mapping for all operators."""
            for operator_widget in self.operator_widgets.values():
                operator_widget.set_camera_indices(camera_indices)
        
        def start_all_cameras(self):
            """Start default cameras for all operators."""
            for operator_widget in self.operator_widgets.values():
                operator_widget.start_default_camera()
        
        def stop_all_cameras(self):
            """Stop all camera captures."""
            for operator_widget in self.operator_widgets.values():
                operator_widget.stop_camera()
        
        def update_camera_frame(self, camera_id: str, image: QImage = None):
            """Update frame for a specific camera."""
            for operator_widget in self.operator_widgets.values():
                operator_widget.update_camera_frame(camera_id, image)
        
        def update_camera_status(self, camera_id: str, status: str, color: str = "#888888"):
            """Update status for a specific camera."""
            for operator_widget in self.operator_widgets.values():
                operator_widget.update_camera_status(camera_id, status, color)


    class ControlButtonsWidget(QGroupBox):
        """Control buttons panel."""
        
        def __init__(self, parent=None):
            super().__init__("Control", parent)
            self.init_ui()
        
        def init_ui(self):
            layout = QVBoxLayout()
            layout.setContentsMargins(12, 18, 12, 12)
            layout.setSpacing(8)
            
            # Start button
            self.start_btn = QPushButton("▶ Start")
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
            layout.addWidget(self.start_btn)
            
            # Stop button
            self.stop_btn = QPushButton("■ Stop")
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
            layout.addWidget(self.stop_btn)
            
            # Refresh button
            self.refresh_btn = QPushButton("↻ Refresh")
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
            layout.addWidget(self.refresh_btn)
            
            layout.addStretch()
            self.setLayout(layout)


    class SubSystemGUI(QMainWindow):
        """
        Sub system GUI window for camera display.
        
        Provides four-camera grid display with control buttons and log.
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
            
            self.init_ui()
            self.connect_signals()
            
            # Update timer for time display
            self.time_timer = QTimer()
            self.time_timer.timeout.connect(self.update_time_display)
            self.time_timer.start(1000)
            self.update_time_display()
            
            # Camera mapping: camera_id -> camera_index
            self.camera_indices = {}
            
            # Auto-detect and start cameras after UI is ready
            QTimer.singleShot(500, self.auto_detect_and_start_cameras)
        
        def init_ui(self):
            """Initialize UI components."""
            self.setWindowTitle("Camera Display - Sub System")
            self.setMinimumSize(1400, 900)
            
            # Apply dark theme
            self.apply_dark_theme()
            
            # Central widget
            central_widget = QWidget()
            self.setCentralWidget(central_widget)
            
            # Main layout
            main_layout = QHBoxLayout()
            main_layout.setContentsMargins(8, 8, 8, 8)
            main_layout.setSpacing(8)
            
            # Main splitter (left: cameras, right: controls+log)
            main_splitter = QSplitter(Qt.Horizontal)
            
            # Left: Camera grid
            camera_area = QWidget()
            camera_layout = QVBoxLayout()
            camera_layout.setContentsMargins(8, 8, 8, 8)
            
            camera_group = QGroupBox("Camera Display")
            camera_group_layout = QVBoxLayout()
            camera_group_layout.setContentsMargins(8, 15, 8, 8)
            
            self.operator_grid = OperatorGridWidget()
            camera_group_layout.addWidget(self.operator_grid)
            camera_group.setLayout(camera_group_layout)
            camera_layout.addWidget(camera_group)
            
            camera_area.setLayout(camera_layout)
            main_splitter.addWidget(camera_area)
            
            # Right: Controls and log
            right_area = QWidget()
            right_layout = QVBoxLayout()
            right_layout.setContentsMargins(8, 8, 8, 8)
            right_layout.setSpacing(8)
            
            # Control buttons
            self.control_buttons = ControlButtonsWidget()
            right_layout.addWidget(self.control_buttons)
            
            # System log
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
            right_layout.addWidget(log_group, 1)  # Take remaining space
            
            right_area.setLayout(right_layout)
            main_splitter.addWidget(right_area)
            
            # Set splitter proportions (70% cameras, 30% controls+log) - ensure right panel has enough space
            main_splitter.setSizes([980, 420])
            # Set minimum sizes to prevent compression
            main_splitter.setChildrenCollapsible(False)
            right_area.setMinimumWidth(400)  # Ensure right panel has minimum width
            main_layout.addWidget(main_splitter)
            
            # Bottom status bar
            self.statusBar().setStyleSheet("""
                QStatusBar {
                    background-color: #1a1a1a;
                    color: #ffffff;
                    border-top: 1px solid #333333;
                    padding: 4px;
                }
            """)
            self.statusBar().showMessage("Camera system initialized")
            
            # Add time label to status bar
            self.time_label = QLabel()
            self.time_label.setStyleSheet("color: #888888; font-size: 10px; padding-left: 10px;")
            self.statusBar().addPermanentWidget(self.time_label)
            
            central_widget.setLayout(main_layout)
            
            # Add initial log message
            self.add_log("Camera display system initialized", "INFO")
        
        def connect_signals(self):
            """Connect signal handlers for interactive controls."""
            self.control_buttons.start_btn.clicked.connect(self.on_start)
            self.control_buttons.stop_btn.clicked.connect(self.on_stop)
            self.control_buttons.refresh_btn.clicked.connect(self.on_refresh)
        
        def on_start(self):
            """Handle start button."""
            self.statusBar().showMessage("System running")
            self.add_log("System started", "INFO")
            if not self.camera_indices:
                self.auto_detect_and_start_cameras()
            else:
                self.operator_grid.start_all_cameras()
        
        def on_stop(self):
            """Handle stop button."""
            self.statusBar().showMessage("System stopped")
            self.add_log("System stopped", "WARNING")
            self.stop_all_cameras()
        
        def on_refresh(self):
            """Handle refresh button."""
            self.add_log("Refreshing camera feeds", "INFO")
            self.stop_all_cameras()
            QTimer.singleShot(1000, self.auto_detect_and_start_cameras)
        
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
        
        def update_camera_frame(self, camera_id: str, image: QImage = None):
            """Update frame for a specific camera (public interface)."""
            self.operator_grid.update_camera_frame(camera_id, image)
        
        def update_camera_status(self, camera_id: str, status: str, color: str = "#888888"):
            """Update status for a specific camera (public interface)."""
            self.operator_grid.update_camera_status(camera_id, status, color)
        
        def detect_available_cameras(self) -> Dict[int, bool]:
            """Detect available camera indices."""
            available = {}
            if not OPENCV_AVAILABLE:
                self.add_log("OpenCV not available, cannot detect cameras", "ERROR")
                return available
            
            self.add_log("Detecting available cameras...", "INFO")
            
            # Test first 10 camera indices
            import platform
            system = platform.system()
            
            if system == "Windows":
                backends = [
                    (cv2.CAP_DSHOW, "DirectShow"),
                    (cv2.CAP_MSMF, "Media Foundation"),
                    (cv2.CAP_ANY, "Any")
                ]
            elif system == "Darwin":  # macOS
                backends = [
                    (cv2.CAP_AVFOUNDATION, "AVFoundation"),
                    (cv2.CAP_ANY, "Any")
                ]
            else:  # Linux and others
                backends = [
                    (cv2.CAP_V4L2, "V4L2"),
                    (cv2.CAP_ANY, "Any")
                ]
            
            for i in range(10):
                try:
                    
                    for backend_id, backend_name in backends:
                        try:
                            cap = cv2.VideoCapture(i, backend_id)
                            if cap.isOpened():
                                ret, frame = cap.read()
                                if ret and frame is not None:
                                    available[i] = True
                                    self.add_log(f"Camera index {i} detected ({backend_name})", "INFO")
                                    cap.release()
                                    break
                                cap.release()
                        except Exception:
                            continue
                except Exception:
                    continue
            
            self.add_log(f"Found {len(available)} available camera(s): {list(available.keys())}", "INFO")
            return available
        
        def auto_detect_and_start_cameras(self):
            """Auto-detect and map cameras to operators."""
            available_cameras = self.detect_available_cameras()
            
            if len(available_cameras) == 0:
                self.add_log("No cameras detected. Please check camera connections.", "WARNING")
                return
            
            available_indices = sorted(available_cameras.keys())
            self.add_log(f"Detected {len(available_indices)} camera(s): {available_indices}", "INFO")
            
            # Map cameras to operator positions
            # Operator 1: left = camera_infront_left, right = camera_top_left
            # Operator 2: left = camera_infront_right, right = camera_top_right
            camera_mapping = {
                "camera_infront_left": available_indices[0] if len(available_indices) > 0 else None,
                "camera_top_left": available_indices[1] if len(available_indices) > 1 else available_indices[0] if len(available_indices) > 0 else None,
                "camera_infront_right": available_indices[2] if len(available_indices) > 2 else available_indices[0] if len(available_indices) > 0 else None,
                "camera_top_right": available_indices[3] if len(available_indices) > 3 else available_indices[1] if len(available_indices) > 1 else available_indices[0] if len(available_indices) > 0 else None,
            }
            
            # Store camera indices
            self.camera_indices = {k: v for k, v in camera_mapping.items() if v is not None}
            
            # Log camera mapping
            for camera_id, camera_index in self.camera_indices.items():
                self.add_log(f"Mapped {camera_id} to camera index {camera_index}", "INFO")
            
            # Set camera indices for operator widgets
            self.operator_grid.set_camera_indices(self.camera_indices)
            
            # Start default cameras (left for each operator) with delay
            QTimer.singleShot(500, self.operator_grid.start_all_cameras)
            self.add_log("Starting default cameras (Left for each operator)...", "INFO")
        
        def stop_all_cameras(self):
            """Stop all cameras."""
            self.operator_grid.stop_all_cameras()
            self.add_log("All cameras stopped", "INFO")
        
        def closeEvent(self, event):
            """Handle window close event."""
            self.add_log("Stopping all cameras...", "INFO")
            self.stop_all_cameras()
            self.add_log("Camera display system shutdown", "INFO")
            event.accept()


def main():
    """Main function to launch sub system GUI."""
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
    gui = SubSystemGUI(config)
    gui.show()
    
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()

