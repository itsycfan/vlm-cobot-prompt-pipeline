"""
Spatial Vision Layer - Stereo Calibration Image Capture Module.

Dual camera calibration image capture GUI for unified 3D interpretation.
Captures images from two external cameras simultaneously for stereo calibration.
Using PyQt5 for better compatibility.
"""

import cv2
import sys
from datetime import datetime
from pathlib import Path
import numpy as np

# Check PyQt5 availability
try:
    from PyQt5.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
        QLabel, QPushButton, QGroupBox, QMessageBox, QSizePolicy, QDialog, QDialogButtonBox,
        QComboBox, QSpinBox
    )
    from PyQt5.QtCore import Qt, QTimer
    from PyQt5.QtGui import QImage, QPixmap, QFont
    PYQT5_AVAILABLE = True
except ImportError:
    PYQT5_AVAILABLE = False
    print("Error: PyQt5 is required. Install with: pip install PyQt5")
    sys.exit(1)


class ModeSelectionDialog(QDialog):
    """Dialog for selecting capture mode: video recording or image capture"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.selected_mode = None
        self.init_ui()
    
    def init_ui(self):
        """Initialize dialog UI"""
        self.setWindowTitle("Select Mode")
        self.setMinimumSize(400, 200)
        
        layout = QVBoxLayout()
        
        # Title
        title_label = QLabel("Please select working mode:")
        title_label.setStyleSheet("font-size: 16px; font-weight: bold; color: #ffffff; padding: 10px;")
        layout.addWidget(title_label)
        
        # Video recording button
        video_button = QPushButton("Record Video")
        video_button.setMinimumSize(300, 60)
        video_button.setStyleSheet("""
            QPushButton {
                background-color: #0066cc;
                color: #ffffff;
                border: none;
                border-radius: 5px;
                font-size: 14px;
                font-weight: bold;
                padding: 10px;
            }
            QPushButton:hover {
                background-color: #0088ff;
            }
        """)
        video_button.clicked.connect(lambda: self.select_mode('video'))
        layout.addWidget(video_button)
        
        # Image capture button
        image_button = QPushButton("Capture Images")
        image_button.setMinimumSize(300, 60)
        image_button.setStyleSheet("""
            QPushButton {
                background-color: #0066cc;
                color: #ffffff;
                border: none;
                border-radius: 5px;
                font-size: 14px;
                font-weight: bold;
                padding: 10px;
            }
            QPushButton:hover {
                background-color: #0088ff;
            }
        """)
        image_button.clicked.connect(lambda: self.select_mode('image'))
        layout.addWidget(image_button)
        
        layout.addStretch()
        self.setLayout(layout)
        
        # Apply dark theme
        self.setStyleSheet("""
            QDialog {
                background-color: #1a1a1a;
            }
        """)
    
    def select_mode(self, mode):
        """Set selected mode and close dialog"""
        self.selected_mode = mode
        self.accept()


class DualCameraCaptureGUI(QMainWindow):
    """GUI for capturing images from two cameras simultaneously"""
    
    def __init__(self):
        super().__init__()
        
        # Camera indices (default values, can be changed by user)
        self.camera_left_index = 0
        self.camera_right_index = 1
        
        # Camera objects
        self.cap_left = None
        self.cap_right = None
        
        # Camera connection status
        self.left_camera_connected = False
        self.right_camera_connected = False
        
        # Camera initialization flag
        self.cameras_initialized = False
        
        # Capture mode: 'video' or 'image'
        self.capture_mode = None
        
        # Video recording state
        self.is_recording = False
        self.video_writer_left = None
        self.video_writer_right = None
        self.video_fps = 30.0
        self.video_width = None
        self.video_height = None
        
        # Countdown state
        self.countdown_timer = None
        self.countdown_remaining = 0
        self.is_counting_down = False
        
        # Capture count
        self.capture_count = 0
        
        # Save directory
        base_path = Path(__file__).parent
        self.save_dir = base_path / "data" / "Layer3SVA" / "calibration_models" / "test_images_capture"
        self.left_dir = self.save_dir / "left"
        self.right_dir = self.save_dir / "right"
        self.video_dir = self.save_dir / "videos"
        
        # Create directories if they don't exist
        self.left_dir.mkdir(parents=True, exist_ok=True)
        self.right_dir.mkdir(parents=True, exist_ok=True)
        self.video_dir.mkdir(parents=True, exist_ok=True)
        
        # Show mode selection dialog
        mode_dialog = ModeSelectionDialog(self)
        if mode_dialog.exec_() == QDialog.Accepted:
            self.capture_mode = mode_dialog.selected_mode
        else:
            # User closed dialog without selection, default to image mode
            self.capture_mode = 'image'
        
        # Setup GUI
        self.init_ui()
        
        # Don't initialize cameras automatically - wait for user to select indices and connect
        # Initialize cameras will be called when user clicks "Connect Cameras" button
        
        # Start video update timer (will show black screens until cameras are connected)
        self.video_timer = QTimer()
        self.video_timer.timeout.connect(self.update_video)
        self.video_timer.start(33)  # ~30 FPS (33ms interval)
        
        # Initialize countdown timer
        self.countdown_timer = QTimer()
        self.countdown_timer.timeout.connect(self.update_countdown)
    
    def keyPressEvent(self, event):
        """Handle keyboard events"""
        if self.capture_mode == 'video':
            if event.key() == Qt.Key_Space:
                if not self.is_counting_down:
                    self.toggle_recording()
                event.accept()
                return
        super().keyPressEvent(event)
    
    def init_ui(self):
        """Initialize UI components"""
        self.setWindowTitle("Dual Camera Calibration Image Capture")
        self.setMinimumSize(1200, 700)
        
        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main layout
        main_layout = QVBoxLayout()
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(10)
        
        # Video display area (horizontal layout for two cameras)
        video_layout = QHBoxLayout()
        video_layout.setSpacing(10)
        
        # Left camera group
        left_group = QGroupBox("Left Camera")
        left_layout = QVBoxLayout()
        left_layout.setContentsMargins(5, 15, 5, 5)
        
        # Camera index selection for left camera
        left_index_layout = QHBoxLayout()
        left_index_label = QLabel("Camera Index:")
        left_index_label.setStyleSheet("color: #ffffff; font-size: 11px;")
        left_index_layout.addWidget(left_index_label)
        self.left_index_spinbox = QSpinBox()
        self.left_index_spinbox.setMinimum(0)
        self.left_index_spinbox.setMaximum(5)  # Support up to 6 cameras (0-5)
        self.left_index_spinbox.setValue(self.camera_left_index)
        self.left_index_spinbox.setStyleSheet("""
            QSpinBox {
                background-color: #2a2a2a;
                color: #ffffff;
                border: 1px solid #555555;
                border-radius: 3px;
                padding: 3px;
                font-size: 11px;
            }
        """)
        self.left_index_spinbox.setEnabled(not self.cameras_initialized)  # Disable when cameras are connected
        left_index_layout.addWidget(self.left_index_spinbox)
        left_index_layout.addStretch()
        left_layout.addLayout(left_index_layout)
        
        self.label_left = QLabel("")
        self.label_left.setAlignment(Qt.AlignCenter)
        self.label_left.setMinimumSize(640, 480)
        self.label_left.setStyleSheet("""
            QLabel {
                background-color: #000000;
                color: #ffffff;
                border: 2px solid #333333;
                border-radius: 4px;
                font-size: 14px;
            }
        """)
        self.label_left.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        left_layout.addWidget(self.label_left)
        
        self.status_left = QLabel("Status: Not connected")
        self.status_left.setStyleSheet("color: #ff0000; font-size: 11px; font-weight: bold;")
        self.status_left.setAlignment(Qt.AlignCenter)
        left_layout.addWidget(self.status_left)
        
        left_group.setLayout(left_layout)
        video_layout.addWidget(left_group, 1)
        
        # Right camera group
        right_group = QGroupBox("Right Camera")
        right_layout = QVBoxLayout()
        right_layout.setContentsMargins(5, 15, 5, 5)
        
        # Camera index selection for right camera
        right_index_layout = QHBoxLayout()
        right_index_label = QLabel("Camera Index:")
        right_index_label.setStyleSheet("color: #ffffff; font-size: 11px;")
        right_index_layout.addWidget(right_index_label)
        self.right_index_spinbox = QSpinBox()
        self.right_index_spinbox.setMinimum(0)
        self.right_index_spinbox.setMaximum(5)  # Support up to 6 cameras (0-5)
        self.right_index_spinbox.setValue(self.camera_right_index)
        self.right_index_spinbox.setStyleSheet("""
            QSpinBox {
                background-color: #2a2a2a;
                color: #ffffff;
                border: 1px solid #555555;
                border-radius: 3px;
                padding: 3px;
                font-size: 11px;
            }
        """)
        self.right_index_spinbox.setEnabled(not self.cameras_initialized)  # Disable when cameras are connected
        right_index_layout.addWidget(self.right_index_spinbox)
        right_index_layout.addStretch()
        right_layout.addLayout(right_index_layout)
        
        self.label_right = QLabel("")
        self.label_right.setAlignment(Qt.AlignCenter)
        self.label_right.setMinimumSize(640, 480)
        self.label_right.setStyleSheet("""
            QLabel {
                background-color: #000000;
                color: #ffffff;
                border: 2px solid #333333;
                border-radius: 4px;
                font-size: 14px;
            }
        """)
        self.label_right.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        right_layout.addWidget(self.label_right)
        
        self.status_right = QLabel("Status: Not connected")
        self.status_right.setStyleSheet("color: #ff0000; font-size: 11px; font-weight: bold;")
        self.status_right.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(self.status_right)
        
        right_group.setLayout(right_layout)
        video_layout.addWidget(right_group, 1)
        
        main_layout.addLayout(video_layout, 1)
        
        # Control panel
        control_layout = QHBoxLayout()
        control_layout.setSpacing(10)
        
        # Buttons
        button_layout = QHBoxLayout()
        button_layout.setSpacing(10)
        
        # Connect Cameras button
        self.connect_button = QPushButton("Connect Cameras")
        self.connect_button.setMinimumSize(150, 40)
        self.connect_button.setStyleSheet("""
            QPushButton {
                background-color: #00a86b;
                color: #ffffff;
                border: none;
                border-radius: 5px;
                font-size: 13px;
                font-weight: bold;
                padding: 8px;
            }
            QPushButton:hover {
                background-color: #00c47a;
            }
            QPushButton:pressed {
                background-color: #008a5a;
            }
            QPushButton:disabled {
                background-color: #555555;
                color: #888888;
            }
        """)
        self.connect_button.clicked.connect(self.connect_cameras)
        button_layout.addWidget(self.connect_button)
        
        # Disconnect All Cameras button
        self.disconnect_button = QPushButton("Disconnect All Cameras")
        self.disconnect_button.setMinimumSize(150, 40)
        self.disconnect_button.setEnabled(False)  # Disabled until cameras are connected
        self.disconnect_button.setStyleSheet("""
            QPushButton {
                background-color: #d32f2f;
                color: #ffffff;
                border: none;
                border-radius: 5px;
                font-size: 13px;
                font-weight: bold;
                padding: 8px;
            }
            QPushButton:hover {
                background-color: #f44336;
            }
            QPushButton:pressed {
                background-color: #b71c1c;
            }
            QPushButton:disabled {
                background-color: #555555;
                color: #888888;
            }
        """)
        self.disconnect_button.clicked.connect(self.disconnect_cameras)
        button_layout.addWidget(self.disconnect_button)
        
        # Create button based on mode
        if self.capture_mode == 'video':
            self.capture_button = QPushButton("Start Recording")
            self.capture_button.clicked.connect(self.toggle_recording)
        else:
            self.capture_button = QPushButton("Capture Images")
            self.capture_button.clicked.connect(self.capture_images)
        
        self.capture_button.setMinimumSize(150, 40)
        self.capture_button.setEnabled(False)  # Disabled until cameras are connected
        self.capture_button.setStyleSheet("""
            QPushButton {
                background-color: #0066cc;
                color: #ffffff;
                border: none;
                border-radius: 5px;
                font-size: 13px;
                font-weight: bold;
                padding: 8px;
            }
            QPushButton:hover {
                background-color: #0088ff;
            }
            QPushButton:pressed {
                background-color: #0055aa;
            }
            QPushButton:disabled {
                background-color: #555555;
                color: #888888;
            }
        """)
        button_layout.addWidget(self.capture_button)
        
        self.exit_button = QPushButton("Exit")
        self.exit_button.setMinimumSize(150, 40)
        self.exit_button.setStyleSheet("""
            QPushButton {
                background-color: #d32f2f;
                color: #ffffff;
                border: none;
                border-radius: 5px;
                font-size: 13px;
                font-weight: bold;
                padding: 8px;
            }
            QPushButton:hover {
                background-color: #f44336;
            }
            QPushButton:pressed {
                background-color: #b71c1c;
            }
        """)
        self.exit_button.clicked.connect(self.close)
        button_layout.addWidget(self.exit_button)
        
        control_layout.addLayout(button_layout)
        control_layout.addStretch()
        
        # Statistics (bottom right)
        if self.capture_mode == 'video':
            self.count_label = QLabel("Recording Status: Not Recording")
        else:
            self.count_label = QLabel("Captures: 0")
        self.count_label.setStyleSheet("color: #ffffff; font-size: 14px; font-weight: bold; padding: 5px;")
        control_layout.addWidget(self.count_label)
        
        main_layout.addLayout(control_layout)
        
        central_widget.setLayout(main_layout)
        
        # Apply dark theme
        self.setStyleSheet("""
            QMainWindow {
                background-color: #1a1a1a;
            }
            QGroupBox {
                font-weight: bold;
                font-size: 13px;
                border: 2px solid #3a3a3a;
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
        """)
    
    def connect_cameras(self):
        """Connect cameras based on selected indices"""
        if not self.cameras_initialized:
            self.init_cameras()
    
    def disconnect_cameras(self):
        """Disconnect and release cameras"""
        # Stop recording if active
        if self.is_recording:
            self.stop_recording()
        
        # Release cameras
        if self.cap_left is not None:
            self.cap_left.release()
            self.cap_left = None
        if self.cap_right is not None:
            self.cap_right.release()
            self.cap_right = None
        
        self.left_camera_connected = False
        self.right_camera_connected = False
        self.cameras_initialized = False
        
        # Update UI
        self.label_left.clear()
        self.label_left.setStyleSheet("""
            QLabel {
                background-color: #000000;
                color: #ffffff;
                border: 2px solid #333333;
                border-radius: 4px;
                font-size: 14px;
            }
        """)
        self.label_right.clear()
        self.label_right.setStyleSheet("""
            QLabel {
                background-color: #000000;
                color: #ffffff;
                border: 2px solid #333333;
                border-radius: 4px;
                font-size: 14px;
            }
        """)
        self.status_left.setText("Status: Not connected")
        self.status_left.setStyleSheet("color: #ff0000; font-size: 11px; font-weight: bold;")
        self.status_right.setText("Status: Not connected")
        self.status_right.setStyleSheet("color: #ff0000; font-size: 11px; font-weight: bold;")
        
        # Enable index selection and update button states
        self.left_index_spinbox.setEnabled(True)
        self.right_index_spinbox.setEnabled(True)
        self.capture_button.setEnabled(False)
        self.connect_button.setEnabled(True)  # Enable connect button
        self.disconnect_button.setEnabled(False)  # Disable disconnect button
        
        print("Cameras disconnected")
    
    def init_cameras(self):
        """Initialize camera connections"""
        # Get camera indices from spinboxes
        self.camera_left_index = self.left_index_spinbox.value()
        self.camera_right_index = self.right_index_spinbox.value()
        
        # Check if both indices are the same
        if self.camera_left_index == self.camera_right_index:
            QMessageBox.warning(
                self,
                "Invalid Camera Selection",
                f"Left and right cameras cannot use the same index ({self.camera_left_index}).\nPlease select different camera indices."
            )
            return
        
        error_messages = []
        
        # Try to open left camera
        try:
            self.cap_left = cv2.VideoCapture(self.camera_left_index)
            if not self.cap_left.isOpened():
                error_msg = f"Failed to open left camera (index {self.camera_left_index})\nPlease check if the camera is connected"
                error_messages.append(error_msg)
                print(f"Warning: Could not open left camera (index {self.camera_left_index})")
                self.cap_left = None
                self.left_camera_connected = False
                self.status_left.setText("Status: Connection Failed")
                self.status_left.setStyleSheet("color: #ff0000; font-size: 11px; font-weight: bold;")
            else:
                # Try to set camera to maximum resolution (don't force lower resolution)
                # Get camera's maximum supported resolution
                self.cap_left.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
                self.cap_left.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
                # Get actual resolution (camera may not support requested resolution)
                actual_width = int(self.cap_left.get(cv2.CAP_PROP_FRAME_WIDTH))
                actual_height = int(self.cap_left.get(cv2.CAP_PROP_FRAME_HEIGHT))
                print(f"Left camera resolution: {actual_width}x{actual_height}")
                self.left_camera_connected = True
                self.status_left.setText("Status: Connected")
                self.status_left.setStyleSheet("color: #00ff00; font-size: 11px; font-weight: bold;")
                print(f"✓ Left camera (index {self.camera_left_index}) connected successfully")
        except Exception as e:
            error_msg = f"Error initializing left camera: {str(e)}"
            error_messages.append(error_msg)
            print(f"Error initializing left camera: {e}")
            self.cap_left = None
            self.left_camera_connected = False
            self.status_left.setText("Status: Initialization Error")
            self.status_left.setStyleSheet("color: #ff0000; font-size: 11px; font-weight: bold;")
        
        # Try to open right camera
        try:
            self.cap_right = cv2.VideoCapture(self.camera_right_index)
            if not self.cap_right.isOpened():
                error_msg = f"Failed to open right camera (index {self.camera_right_index})\nPlease check if the camera is connected"
                error_messages.append(error_msg)
                print(f"Warning: Could not open right camera (index {self.camera_right_index})")
                self.cap_right = None
                self.right_camera_connected = False
                self.status_right.setText("Status: Connection Failed")
                self.status_right.setStyleSheet("color: #ff0000; font-size: 11px; font-weight: bold;")
            else:
                # Try to set camera to maximum resolution (don't force lower resolution)
                # Get camera's maximum supported resolution
                self.cap_right.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
                self.cap_right.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
                # Get actual resolution (camera may not support requested resolution)
                actual_width = int(self.cap_right.get(cv2.CAP_PROP_FRAME_WIDTH))
                actual_height = int(self.cap_right.get(cv2.CAP_PROP_FRAME_HEIGHT))
                print(f"Right camera resolution: {actual_width}x{actual_height}")
                self.right_camera_connected = True
                self.status_right.setText("Status: Connected")
                self.status_right.setStyleSheet("color: #00ff00; font-size: 11px; font-weight: bold;")
                print(f"✓ Right camera (index {self.camera_right_index}) connected successfully")
        except Exception as e:
            error_msg = f"Error initializing right camera: {str(e)}"
            error_messages.append(error_msg)
            print(f"Error initializing right camera: {e}")
            self.cap_right = None
            self.right_camera_connected = False
            self.status_right.setText("Status: Initialization Error")
            self.status_right.setStyleSheet("color: #ff0000; font-size: 11px; font-weight: bold;")
        
        # Update initialization status
        if self.left_camera_connected or self.right_camera_connected:
            self.cameras_initialized = True
            # Disable index selection and update button states
            self.left_index_spinbox.setEnabled(False)
            self.right_index_spinbox.setEnabled(False)
            self.capture_button.setEnabled(True)
            self.connect_button.setEnabled(False)  # Disable connect button when cameras are connected
            self.disconnect_button.setEnabled(True)  # Enable disconnect button
        
        # Show error messages if any camera failed
        if error_messages:
            error_text = "\n\n".join(error_messages)
            QMessageBox.warning(
                self,
                "Camera Connection Warning",
                f"Some cameras failed to connect:\n\n{error_text}\n\nThe program will continue, but disconnected cameras cannot be used.\nPlease check camera connections and try again."
            )
        
        # Check if both cameras failed
        if not self.left_camera_connected and not self.right_camera_connected:
            QMessageBox.critical(
                self,
                "Camera Connection Error",
                "All cameras failed to connect!\n\nPlease check:\n1. Cameras are properly connected\n2. Camera indices are correct\n3. Cameras are not being used by other programs\n\nYou can try different camera indices and click 'Connect Cameras' again."
            )
            self.cameras_initialized = False
            self.left_index_spinbox.setEnabled(True)
            self.right_index_spinbox.setEnabled(True)
            self.capture_button.setEnabled(False)
            self.connect_button.setEnabled(True)  # Keep connect button enabled
            self.disconnect_button.setEnabled(False)  # Keep disconnect button disabled
    
    def cv2_to_qimage(self, cv_img):
        """Convert OpenCV image (BGR) to QImage (RGB)"""
        try:
            height, width, channel = cv_img.shape
            bytes_per_line = 3 * width
            # Convert BGR to RGB
            rgb_image = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
            q_image = QImage(rgb_image.data, width, height, bytes_per_line, QImage.Format_RGB888)
            return q_image
        except Exception as e:
            print(f"Error converting image: {e}")
            return None
    
    def update_video(self):
        """Update video frames in GUI"""
        # Read left camera
        if self.cap_left is not None and self.left_camera_connected:
            try:
                ret_left, frame_left = self.cap_left.read()
                if ret_left:
                    # Write to video file if recording
                    if self.is_recording and self.video_writer_left is not None:
                        self.video_writer_left.write(frame_left)
                    
                    # Resize frame for display
                    display_frame = cv2.resize(frame_left.copy(), (640, 480))
                    # Convert to QImage
                    q_image = self.cv2_to_qimage(display_frame)
                    if q_image:
                        pixmap = QPixmap.fromImage(q_image)
                        # Scale to fit label while maintaining aspect ratio
                        scaled_pixmap = pixmap.scaled(
                            self.label_left.size(),
                            Qt.KeepAspectRatio,
                            Qt.SmoothTransformation
                        )
                        self.label_left.setPixmap(scaled_pixmap)
                    else:
                        self.label_left.setText("Left Camera: Image Conversion Failed")
                        self.label_left.setStyleSheet("""
                            QLabel {
                                background-color: #000000;
                                color: #ffff00;
                                border: 2px solid #333333;
                                border-radius: 4px;
                                font-size: 14px;
                            }
                        """)
                else:
                    self.label_left.setText("Left Camera: No Signal")
                    self.label_left.setStyleSheet("""
                        QLabel {
                            background-color: #000000;
                            color: #ffff00;
                            border: 2px solid #333333;
                            border-radius: 4px;
                            font-size: 14px;
                        }
                    """)
                    self.left_camera_connected = False
                    self.status_left.setText("Status: No Signal")
                    self.status_left.setStyleSheet("color: #ff8800; font-size: 11px; font-weight: bold;")
            except Exception as e:
                print(f"Error reading left camera: {e}")
                self.label_left.setText(f"Left Camera: Read Error\n{str(e)}")
                self.label_left.setStyleSheet("""
                    QLabel {
                        background-color: #000000;
                        color: #ff0000;
                        border: 2px solid #333333;
                        border-radius: 4px;
                        font-size: 14px;
                    }
                """)
                self.left_camera_connected = False
                self.status_left.setText("Status: Read Error")
                self.status_left.setStyleSheet("color: #ff0000; font-size: 11px; font-weight: bold;")
        else:
            if not self.left_camera_connected:
                self.label_left.setText("Left Camera: Not Connected\nPlease check camera connection")
                self.label_left.setStyleSheet("""
                    QLabel {
                        background-color: #000000;
                        color: #ff0000;
                        border: 2px solid #333333;
                        border-radius: 4px;
                        font-size: 14px;
                    }
                """)
        
        # Read right camera
        if self.cap_right is not None and self.right_camera_connected:
            try:
                ret_right, frame_right = self.cap_right.read()
                if ret_right:
                    # Write to video file if recording
                    if self.is_recording and self.video_writer_right is not None:
                        self.video_writer_right.write(frame_right)
                    
                    # Resize frame for display
                    display_frame = cv2.resize(frame_right.copy(), (640, 480))
                    # Convert to QImage
                    q_image = self.cv2_to_qimage(display_frame)
                    if q_image:
                        pixmap = QPixmap.fromImage(q_image)
                        # Scale to fit label while maintaining aspect ratio
                        scaled_pixmap = pixmap.scaled(
                            self.label_right.size(),
                            Qt.KeepAspectRatio,
                            Qt.SmoothTransformation
                        )
                        self.label_right.setPixmap(scaled_pixmap)
                    else:
                        self.label_right.setText("Right Camera: Image Conversion Failed")
                        self.label_right.setStyleSheet("""
                            QLabel {
                                background-color: #000000;
                                color: #ffff00;
                                border: 2px solid #333333;
                                border-radius: 4px;
                                font-size: 14px;
                            }
                        """)
                else:
                    self.label_right.setText("Right Camera: No Signal")
                    self.label_right.setStyleSheet("""
                        QLabel {
                            background-color: #000000;
                            color: #ffff00;
                            border: 2px solid #333333;
                            border-radius: 4px;
                            font-size: 14px;
                        }
                    """)
                    self.right_camera_connected = False
                    self.status_right.setText("Status: No Signal")
                    self.status_right.setStyleSheet("color: #ff8800; font-size: 11px; font-weight: bold;")
            except Exception as e:
                print(f"Error reading right camera: {e}")
                self.label_right.setText(f"Right Camera: Read Error\n{str(e)}")
                self.label_right.setStyleSheet("""
                    QLabel {
                        background-color: #000000;
                        color: #ff0000;
                        border: 2px solid #333333;
                        border-radius: 4px;
                        font-size: 14px;
                    }
                """)
                self.right_camera_connected = False
                self.status_right.setText("Status: Read Error")
                self.status_right.setStyleSheet("color: #ff0000; font-size: 11px; font-weight: bold;")
        else:
            if not self.right_camera_connected:
                self.label_right.setText("Right Camera: Not Connected\nPlease check camera connection")
                self.label_right.setStyleSheet("""
                    QLabel {
                        background-color: #000000;
                        color: #ff0000;
                        border: 2px solid #333333;
                        border-radius: 4px;
                        font-size: 14px;
                    }
                """)
    
    def capture_images(self):
        """Capture images from both cameras simultaneously"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]  # Include milliseconds
        capture_results = []
        errors = []
        
        # Capture left camera
        if self.cap_left is not None and self.left_camera_connected:
            try:
                ret_left, frame_left = self.cap_left.read()
                if ret_left:
                    # Save original resolution image with maximum quality
                    filename_left = f"{timestamp}_testimageleft.jpg"
                    filepath_left = self.left_dir / filename_left
                    # Use maximum JPEG quality (100) to minimize compression
                    success = cv2.imwrite(str(filepath_left), frame_left, [cv2.IMWRITE_JPEG_QUALITY, 100])
                    if success:
                        print(f"Saved left image: {filepath_left}")
                        capture_results.append(f"Left Camera: Saved Successfully")
                    else:
                        error_msg = "Left Camera: Save Failed"
                        errors.append(error_msg)
                        print(f"Warning: Failed to save left image")
                else:
                    error_msg = "Left Camera: Unable to Read Frame"
                    errors.append(error_msg)
                    print("Warning: Failed to capture from left camera")
            except Exception as e:
                error_msg = f"Left Camera: Capture Error - {str(e)}"
                errors.append(error_msg)
                print(f"Error capturing left camera: {e}")
        else:
            error_msg = "Left Camera: Not Connected or Unavailable"
            errors.append(error_msg)
            print("Warning: Left camera not available")
        
        # Capture right camera
        if self.cap_right is not None and self.right_camera_connected:
            try:
                ret_right, frame_right = self.cap_right.read()
                if ret_right:
                    # Save original resolution image with maximum quality
                    filename_right = f"{timestamp}_testimageright.jpg"
                    filepath_right = self.right_dir / filename_right
                    # Use maximum JPEG quality (100) to minimize compression
                    success = cv2.imwrite(str(filepath_right), frame_right, [cv2.IMWRITE_JPEG_QUALITY, 100])
                    if success:
                        print(f"Saved right image: {filepath_right}")
                        capture_results.append(f"Right Camera: Saved Successfully")
                    else:
                        error_msg = "Right Camera: Save Failed"
                        errors.append(error_msg)
                        print(f"Warning: Failed to save right image")
                else:
                    error_msg = "Right Camera: Unable to Read Frame"
                    errors.append(error_msg)
                    print("Warning: Failed to capture from right camera")
            except Exception as e:
                error_msg = f"Right Camera: Capture Error - {str(e)}"
                errors.append(error_msg)
                print(f"Error capturing right camera: {e}")
        else:
            error_msg = "Right Camera: Not Connected or Unavailable"
            errors.append(error_msg)
            print("Warning: Right camera not available")
        
        # Update capture count
        self.capture_count += 1
        self.count_label.setText(f"Captures: {self.capture_count}")
        
        # Show result message
        if errors:
            if capture_results:
                message = "Capture Results:\n" + "\n".join(capture_results) + "\n\nErrors:\n" + "\n".join(errors)
                QMessageBox.warning(self, "Partial Capture Failed", message)
            else:
                message = "All cameras failed to capture:\n\n" + "\n".join(errors)
                QMessageBox.critical(self, "Capture Failed", message)
        elif capture_results:
            QMessageBox.information(self, "Capture Successful", "\n".join(capture_results))
    
    def toggle_recording(self):
        """Start or stop video recording with countdown"""
        if not self.is_recording:
            # Start countdown before recording
            if not self.is_counting_down:
                self.start_countdown()
        else:
            # Stop recording immediately (no countdown for stopping)
            self.stop_recording()
    
    def start_countdown(self):
        """Start 3-second countdown before recording"""
        if self.is_counting_down:
            return
        
        self.is_counting_down = True
        self.countdown_remaining = 3
        
        # Disable button during countdown
        self.capture_button.setEnabled(False)
        
        # Show initial countdown (3)
        self.count_label.setText(f"Countdown: {self.countdown_remaining}")
        self.count_label.setStyleSheet("color: #ffaa00; font-size: 20px; font-weight: bold; padding: 5px;")
        
        # Start countdown timer (update every 1 second)
        self.countdown_timer.start(1000)
    
    def update_countdown(self):
        """Update countdown display and start recording when countdown reaches 0"""
        self.countdown_remaining -= 1
        
        if self.countdown_remaining > 0:
            # Update countdown display
            self.count_label.setText(f"Countdown: {self.countdown_remaining}")
        else:
            # Countdown finished, start actual recording
            self.countdown_timer.stop()
            self.is_counting_down = False
            self.capture_button.setEnabled(True)
            # Start the actual recording
            self.start_recording()
    
    def start_recording(self):
        """Start video recording for both cameras"""
        if not self.left_camera_connected and not self.right_camera_connected:
            QMessageBox.warning(self, "Recording Failed", "No available cameras for recording")
            return
        
        # Get video properties from first available camera
        # Use fixed 30.0 FPS to match the video update timer (33ms = ~30 FPS)
        # Camera-reported FPS is often incorrect (0 or very small values)
        self.video_fps = 30.0
        
        if self.cap_left is not None and self.left_camera_connected:
            self.video_width = int(self.cap_left.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.video_height = int(self.cap_left.get(cv2.CAP_PROP_FRAME_HEIGHT))
            camera_fps = self.cap_left.get(cv2.CAP_PROP_FPS)
            print(f"Left camera reported FPS: {camera_fps}, using fixed FPS: {self.video_fps}")
        elif self.cap_right is not None and self.right_camera_connected:
            self.video_width = int(self.cap_right.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.video_height = int(self.cap_right.get(cv2.CAP_PROP_FRAME_HEIGHT))
            camera_fps = self.cap_right.get(cv2.CAP_PROP_FPS)
            print(f"Right camera reported FPS: {camera_fps}, using fixed FPS: {self.video_fps}")
        else:
            QMessageBox.warning(self, "Recording Failed", "Unable to get camera parameters")
            return
        
        print(f"Video recording parameters: {self.video_width}x{self.video_height} @ {self.video_fps} FPS")
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        errors = []
        
        # Initialize left camera video writer
        if self.cap_left is not None and self.left_camera_connected:
            try:
                filename_left = f"{timestamp}_left.mp4"
                filepath_left = self.video_dir / filename_left
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                self.video_writer_left = cv2.VideoWriter(
                    str(filepath_left),
                    fourcc,
                    self.video_fps,
                    (self.video_width, self.video_height)
                )
                if not self.video_writer_left.isOpened():
                    error_msg = "Left Camera: Unable to Create Video File"
                    errors.append(error_msg)
                    self.video_writer_left = None
                    print(f"Warning: Failed to create left video writer")
                else:
                    print(f"Started recording left camera: {filepath_left}")
            except Exception as e:
                error_msg = f"Left Camera: Initialization Error - {str(e)}"
                errors.append(error_msg)
                self.video_writer_left = None
                print(f"Error initializing left video writer: {e}")
        
        # Initialize right camera video writer
        if self.cap_right is not None and self.right_camera_connected:
            try:
                filename_right = f"{timestamp}_right.mp4"
                filepath_right = self.video_dir / filename_right
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                self.video_writer_right = cv2.VideoWriter(
                    str(filepath_right),
                    fourcc,
                    self.video_fps,
                    (self.video_width, self.video_height)
                )
                if not self.video_writer_right.isOpened():
                    error_msg = "Right Camera: Unable to Create Video File"
                    errors.append(error_msg)
                    self.video_writer_right = None
                    print(f"Warning: Failed to create right video writer")
                else:
                    print(f"Started recording right camera: {filepath_right}")
            except Exception as e:
                error_msg = f"Right Camera: Initialization Error - {str(e)}"
                errors.append(error_msg)
                self.video_writer_right = None
                print(f"Error initializing right video writer: {e}")
        
        if errors:
            if self.video_writer_left is None and self.video_writer_right is None:
                QMessageBox.critical(self, "Recording Failed", "Unable to initialize any video recorder:\n\n" + "\n".join(errors))
                return
            else:
                QMessageBox.warning(self, "Partial Recording Failed", "Some camera recording initialization failed:\n\n" + "\n".join(errors))
        
        # Start recording
        self.is_recording = True
        self.capture_button.setText("Stop Recording")
        self.capture_button.setStyleSheet("""
            QPushButton {
                background-color: #d32f2f;
                color: #ffffff;
                border: none;
                border-radius: 5px;
                font-size: 13px;
                font-weight: bold;
                padding: 8px;
            }
            QPushButton:hover {
                background-color: #f44336;
            }
            QPushButton:pressed {
                background-color: #b71c1c;
            }
        """)
        self.count_label.setText("Recording Status: Recording...")
        self.count_label.setStyleSheet("color: #ff0000; font-size: 14px; font-weight: bold; padding: 5px;")
    
    def stop_recording(self):
        """Stop video recording and release video writers"""
        self.is_recording = False
        
        # Release video writers
        if self.video_writer_left is not None:
            self.video_writer_left.release()
            self.video_writer_left = None
            print("Stopped recording left camera")
        
        if self.video_writer_right is not None:
            self.video_writer_right.release()
            self.video_writer_right = None
            print("Stopped recording right camera")
        
        # Update UI
        self.capture_button.setText("Start Recording")
        self.capture_button.setStyleSheet("""
            QPushButton {
                background-color: #0066cc;
                color: #ffffff;
                border: none;
                border-radius: 5px;
                font-size: 13px;
                font-weight: bold;
                padding: 8px;
            }
            QPushButton:hover {
                background-color: #0088ff;
            }
            QPushButton:pressed {
                background-color: #0055aa;
            }
        """)
        self.count_label.setText("Recording Status: Recording Stopped")
        self.count_label.setStyleSheet("color: #00ff00; font-size: 14px; font-weight: bold; padding: 5px;")
        
        QMessageBox.information(self, "Recording Complete", "Video recording has been stopped and saved")
    
    def closeEvent(self, event):
        """Handle window close event"""
        # Stop countdown if active
        if self.is_counting_down:
            self.countdown_timer.stop()
            self.is_counting_down = False
        
        # Stop recording if active
        if self.is_recording:
            self.stop_recording()
        
        # Stop video timer
        if hasattr(self, 'video_timer'):
            self.video_timer.stop()
        
        # Disconnect cameras if connected
        if self.cameras_initialized:
            self.disconnect_cameras()
        
        print("Application closed. Cameras released.")
        event.accept()


def main():
    """Main function to run the GUI"""
    if not PYQT5_AVAILABLE:
        print("Error: PyQt5 is required. Install with: pip install PyQt5")
        sys.exit(1)
    
    app = QApplication(sys.argv)
    
    # Set application style
    app.setStyle('Fusion')
    
    # Create and show GUI
    window = DualCameraCaptureGUI()
    window.show()
    
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
