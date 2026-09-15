"""
Layer 4 CGC - Key Points Record Module.

Calibration tool for recording correspondence between robot arm TCP and camera pixel coordinates.
Captures images from two cameras, allows clicking to mark points, and saves calibration data.
"""

import cv2
import sys
import json
from datetime import datetime
from pathlib import Path
import numpy as np

# Check PyQt5 availability
try:
    from PyQt5.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
        QLabel, QPushButton, QGroupBox, QMessageBox, QSizePolicy,
        QLineEdit, QFormLayout
    )
    from PyQt5.QtCore import Qt, QTimer, pyqtSignal
    from PyQt5.QtGui import QImage, QPixmap, QFont, QMouseEvent
    PYQT5_AVAILABLE = True
except ImportError:
    PYQT5_AVAILABLE = False
    print("Error: PyQt5 is required. Install with: pip install PyQt5")
    sys.exit(1)


class ClickableLabel(QLabel):
    """Custom QLabel that emits mouse click events with pixel coordinates"""
    
    clicked = pyqtSignal(int, int, str)  # x, y, camera_side
    
    def __init__(self, camera_side, parent=None):
        super().__init__(parent)
        self.camera_side = camera_side  # 'left' or 'right'
        self.setMouseTracking(False)
        self.original_image_size = None  # (width, height) of original image
    
    def set_original_image_size(self, width, height):
        """Set the original image size for coordinate conversion"""
        self.original_image_size = (width, height)
    
    def mousePressEvent(self, event: QMouseEvent):
        """Handle mouse click events"""
        if event.button() == Qt.LeftButton:
            # Get click position relative to label
            click_x = event.x()
            click_y = event.y()
            
            # Get the pixmap to calculate actual image coordinates
            pixmap = self.pixmap()
            if pixmap and self.original_image_size:
                label_size = self.size()
                pixmap_size = pixmap.size()
                orig_width, orig_height = self.original_image_size
                
                # Calculate how the pixmap is scaled and positioned in the label
                # The pixmap is scaled to fit while maintaining aspect ratio
                scale_factor = min(
                    label_size.width() / pixmap_size.width(),
                    label_size.height() / pixmap_size.height()
                )
                
                # Calculate the actual displayed size of the pixmap
                displayed_width = pixmap_size.width() * scale_factor
                displayed_height = pixmap_size.height() * scale_factor
                
                # Calculate offset (centered)
                offset_x = (label_size.width() - displayed_width) / 2
                offset_y = (label_size.height() - displayed_height) / 2
                
                # Adjust click coordinates relative to displayed image
                relative_x = click_x - offset_x
                relative_y = click_y - offset_y
                
                # Clamp to displayed image bounds
                relative_x = max(0, min(relative_x, displayed_width - 1))
                relative_y = max(0, min(relative_y, displayed_height - 1))
                
                # Convert to pixmap coordinates (640x480)
                pixmap_x = int(relative_x / scale_factor)
                pixmap_y = int(relative_y / scale_factor)
                
                # Clamp to pixmap bounds
                pixmap_x = max(0, min(pixmap_x, pixmap_size.width() - 1))
                pixmap_y = max(0, min(pixmap_y, pixmap_size.height() - 1))
                
                # Convert to original image coordinates
                # The display pixmap is 640x480, we need to scale to original size
                scale_to_original_x = orig_width / pixmap_size.width()
                scale_to_original_y = orig_height / pixmap_size.height()
                
                img_x = int(pixmap_x * scale_to_original_x)
                img_y = int(pixmap_y * scale_to_original_y)
                
                # Clamp to original image bounds
                img_x = max(0, min(img_x, orig_width - 1))
                img_y = max(0, min(img_y, orig_height - 1))
                
                # Emit signal with original image coordinates
                self.clicked.emit(img_x, img_y, self.camera_side)
            elif pixmap:
                # Fallback: use pixmap coordinates if original size not set
                label_size = self.size()
                pixmap_size = pixmap.size()
                
                scale_factor = min(
                    label_size.width() / pixmap_size.width(),
                    label_size.height() / pixmap_size.height()
                )
                
                displayed_width = pixmap_size.width() * scale_factor
                displayed_height = pixmap_size.height() * scale_factor
                
                offset_x = (label_size.width() - displayed_width) / 2
                offset_y = (label_size.height() - displayed_height) / 2
                
                relative_x = click_x - offset_x
                relative_y = click_y - offset_y
                
                relative_x = max(0, min(relative_x, displayed_width - 1))
                relative_y = max(0, min(relative_y, displayed_height - 1))
                
                img_x = int(relative_x / scale_factor)
                img_y = int(relative_y / scale_factor)
                
                img_x = max(0, min(img_x, pixmap_size.width() - 1))
                img_y = max(0, min(img_y, pixmap_size.height() - 1))
                
                self.clicked.emit(img_x, img_y, self.camera_side)


class KeyPointsRecordGUI(QMainWindow):
    """GUI for recording key points calibration data"""
    
    def __init__(self):
        super().__init__()
        
        # Camera indices (same as reference file)
        self.camera_left_index = 1
        self.camera_right_index = 0
        
        # Camera objects
        self.cap_left = None
        self.cap_right = None
        
        # Camera connection status
        self.left_camera_connected = False
        self.right_camera_connected = False
        
        # Current frames (full resolution)
        self.current_frame_left = None
        self.current_frame_right = None
        
        # Current frames with markers (for saving)
        self.marked_frame_left = None
        self.marked_frame_right = None
        
        # Clicked points storage
        self.clicked_points = {
            'left': [],   # List of (x, y) tuples
            'right': []   # List of (x, y) tuples
        }
        
        # Save directory
        base_path = Path(__file__).parent
        self.save_dir = base_path / "data" / "Layer4CGC" / "key_point_records"
        self.save_dir.mkdir(parents=True, exist_ok=True)
        
        # JSON file path
        self.json_file = self.save_dir / "key_points_records.json"
        
        # Setup GUI
        self.init_ui()
        
        # Initialize cameras
        self.init_cameras()
        
        # Start video update timer
        self.video_timer = QTimer()
        self.video_timer.timeout.connect(self.update_video)
        self.video_timer.start(33)  # ~30 FPS (33ms interval)
    
    def init_ui(self):
        """Initialize UI components"""
        self.setWindowTitle("Key Points Calibration Tool")
        self.setMinimumSize(1400, 800)
        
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
        left_group = QGroupBox("Left Camera - Click to mark points")
        left_layout = QVBoxLayout()
        left_layout.setContentsMargins(5, 15, 5, 5)
        
        self.label_left = ClickableLabel('left')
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
        self.label_left.clicked.connect(self.on_image_clicked)
        left_layout.addWidget(self.label_left)
        
        self.status_left = QLabel("Status: Not connected")
        self.status_left.setStyleSheet("color: #ff0000; font-size: 11px; font-weight: bold;")
        self.status_left.setAlignment(Qt.AlignCenter)
        left_layout.addWidget(self.status_left)
        
        left_group.setLayout(left_layout)
        video_layout.addWidget(left_group, 1)
        
        # Right camera group
        right_group = QGroupBox("Right Camera - Click to mark points")
        right_layout = QVBoxLayout()
        right_layout.setContentsMargins(5, 15, 5, 5)
        
        self.label_right = ClickableLabel('right')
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
        self.label_right.clicked.connect(self.on_image_clicked)
        right_layout.addWidget(self.label_right)
        
        self.status_right = QLabel("Status: Not connected")
        self.status_right.setStyleSheet("color: #ff0000; font-size: 11px; font-weight: bold;")
        self.status_right.setAlignment(Qt.AlignCenter)
        right_layout.addWidget(self.status_right)
        
        right_group.setLayout(right_layout)
        video_layout.addWidget(right_group, 1)
        
        main_layout.addLayout(video_layout, 1)
        
        # Input panel
        input_group = QGroupBox("Calibration Data Input")
        input_layout = QFormLayout()
        input_layout.setSpacing(10)
        
        # Point name input
        self.point_name_input = QLineEdit()
        self.point_name_input.setPlaceholderText("e.g., point_A")
        self.point_name_input.setMinimumHeight(30)
        input_layout.addRow("Point Name:", self.point_name_input)
        
        # TCP coordinates input
        tcp_layout = QHBoxLayout()
        self.tcp_x = QLineEdit()
        self.tcp_x.setPlaceholderText("x")
        self.tcp_y = QLineEdit()
        self.tcp_y.setPlaceholderText("y")
        self.tcp_z = QLineEdit()
        self.tcp_z.setPlaceholderText("z")
        self.tcp_rx = QLineEdit()
        self.tcp_rx.setPlaceholderText("rx")
        self.tcp_ry = QLineEdit()
        self.tcp_ry.setPlaceholderText("ry")
        self.tcp_rz = QLineEdit()
        self.tcp_rz.setPlaceholderText("rz")
        
        for widget in [self.tcp_x, self.tcp_y, self.tcp_z, self.tcp_rx, self.tcp_ry, self.tcp_rz]:
            widget.setMinimumHeight(30)
            widget.setMaximumWidth(100)
            tcp_layout.addWidget(widget)
        
        tcp_widget = QWidget()
        tcp_widget.setLayout(tcp_layout)
        input_layout.addRow("TCP Coordinates (x, y, z, rx, ry, rz):", tcp_widget)
        
        input_group.setLayout(input_layout)
        main_layout.addWidget(input_group)
        
        # Control panel
        control_layout = QHBoxLayout()
        control_layout.setSpacing(10)
        
        # Clear points button
        self.clear_button = QPushButton("Clear Points")
        self.clear_button.setMinimumSize(120, 40)
        self.clear_button.setStyleSheet("""
            QPushButton {
                background-color: #ff8800;
                color: #ffffff;
                border: none;
                border-radius: 5px;
                font-size: 13px;
                font-weight: bold;
                padding: 8px;
            }
            QPushButton:hover {
                background-color: #ffaa00;
            }
            QPushButton:pressed {
                background-color: #cc6600;
            }
        """)
        self.clear_button.clicked.connect(self.clear_points)
        control_layout.addWidget(self.clear_button)
        
        # Save button
        self.save_button = QPushButton("Save")
        self.save_button.setMinimumSize(150, 40)
        self.save_button.setStyleSheet("""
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
        self.save_button.clicked.connect(self.save_data)
        control_layout.addWidget(self.save_button)
        
        # Exit button
        self.exit_button = QPushButton("Exit")
        self.exit_button.setMinimumSize(120, 40)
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
        control_layout.addWidget(self.exit_button)
        
        control_layout.addStretch()
        
        # Status label
        self.status_label = QLabel("Ready")
        self.status_label.setStyleSheet("color: #ffffff; font-size: 14px; font-weight: bold; padding: 5px;")
        control_layout.addWidget(self.status_label)
        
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
            QLineEdit {
                background-color: #2a2a2a;
                color: #ffffff;
                border: 1px solid #444444;
                border-radius: 3px;
                padding: 5px;
                font-size: 12px;
            }
            QLineEdit:focus {
                border: 2px solid #0066cc;
            }
            QLabel {
                color: #e0e0e0;
            }
        """)
    
    def init_cameras(self):
        """Initialize camera connections"""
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
                # Set camera to maximum resolution
                self.cap_left.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
                self.cap_left.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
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
                # Set camera to maximum resolution
                self.cap_right.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
                self.cap_right.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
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
        
        # Show error messages if any camera failed
        if error_messages:
            error_text = "\n\n".join(error_messages)
            QMessageBox.warning(
                self,
                "Camera Connection Warning",
                f"Some cameras failed to connect:\n\n{error_text}\n\nThe program will continue, but disconnected cameras cannot be used.\nPlease check camera connections and restart the program."
            )
        
        # Check if both cameras failed
        if not self.left_camera_connected and not self.right_camera_connected:
            QMessageBox.critical(
                self,
                "Camera Connection Error",
                "All cameras failed to connect!\n\nPlease check:\n1. Cameras are properly connected\n2. Camera indices are correct (current: left=1, right=0)\n3. Cameras are not being used by other programs\n\nThe program will continue, but cannot capture images."
            )
    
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
    
    def draw_markers(self, frame, points):
        """Draw circular markers on frame at specified points"""
        marked_frame = frame.copy()
        for x, y in points:
            cv2.circle(marked_frame, (x, y), 10, (0, 255, 0), 2)  # Green circle, 2px thick
            cv2.circle(marked_frame, (x, y), 2, (0, 255, 0), -1)  # Filled center point
        return marked_frame
    
    def update_video(self):
        """Update video frames in GUI"""
        # Read left camera
        if self.cap_left is not None and self.left_camera_connected:
            try:
                ret_left, frame_left = self.cap_left.read()
                if ret_left:
                    # Store full resolution frame
                    self.current_frame_left = frame_left.copy()
                    
                    # Draw markers on frame
                    marked_frame = self.draw_markers(frame_left, self.clicked_points['left'])
                    self.marked_frame_left = marked_frame.copy()
                    
                    # Get original frame dimensions
                    orig_height, orig_width = frame_left.shape[:2]
                    
                    # Resize frame for display
                    display_frame = cv2.resize(marked_frame, (640, 480))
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
                        # Set original image size for coordinate conversion
                        self.label_left.set_original_image_size(orig_width, orig_height)
                    else:
                        self.label_left.setText("Left Camera: Image Conversion Failed")
                else:
                    self.label_left.setText("Left Camera: No Signal")
                    self.left_camera_connected = False
                    self.status_left.setText("Status: No Signal")
                    self.status_left.setStyleSheet("color: #ff8800; font-size: 11px; font-weight: bold;")
            except Exception as e:
                print(f"Error reading left camera: {e}")
                self.label_left.setText(f"Left Camera: Read Error\n{str(e)}")
                self.left_camera_connected = False
                self.status_left.setText("Status: Read Error")
                self.status_left.setStyleSheet("color: #ff0000; font-size: 11px; font-weight: bold;")
        else:
            if not self.left_camera_connected:
                self.label_left.setText("Left Camera: Not Connected\nPlease check camera connection")
        
        # Read right camera
        if self.cap_right is not None and self.right_camera_connected:
            try:
                ret_right, frame_right = self.cap_right.read()
                if ret_right:
                    # Store full resolution frame
                    self.current_frame_right = frame_right.copy()
                    
                    # Draw markers on frame
                    marked_frame = self.draw_markers(frame_right, self.clicked_points['right'])
                    self.marked_frame_right = marked_frame.copy()
                    
                    # Get original frame dimensions
                    orig_height, orig_width = frame_right.shape[:2]
                    
                    # Resize frame for display
                    display_frame = cv2.resize(marked_frame, (640, 480))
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
                        # Set original image size for coordinate conversion
                        self.label_right.set_original_image_size(orig_width, orig_height)
                    else:
                        self.label_right.setText("Right Camera: Image Conversion Failed")
                else:
                    self.label_right.setText("Right Camera: No Signal")
                    self.right_camera_connected = False
                    self.status_right.setText("Status: No Signal")
                    self.status_right.setStyleSheet("color: #ff8800; font-size: 11px; font-weight: bold;")
            except Exception as e:
                print(f"Error reading right camera: {e}")
                self.label_right.setText(f"Right Camera: Read Error\n{str(e)}")
                self.right_camera_connected = False
                self.status_right.setText("Status: Read Error")
                self.status_right.setStyleSheet("color: #ff0000; font-size: 11px; font-weight: bold;")
        else:
            if not self.right_camera_connected:
                self.label_right.setText("Right Camera: Not Connected\nPlease check camera connection")
    
    def on_image_clicked(self, x, y, camera_side):
        """Handle image click events"""
        # Add point to clicked points list
        self.clicked_points[camera_side].append((x, y))
        print(f"Point added to {camera_side} camera: ({x}, {y})")
        self.status_label.setText(f"Point added to {camera_side} camera: ({x}, {y})")
    
    def clear_points(self):
        """Clear all clicked points"""
        self.clicked_points['left'] = []
        self.clicked_points['right'] = []
        self.status_label.setText("All points cleared")
        print("All points cleared")
    
    def save_data(self):
        """Save calibration data to files"""
        # Validate inputs
        point_name = self.point_name_input.text().strip()
        if not point_name:
            QMessageBox.warning(self, "Validation Error", "Please enter a point name.")
            return
        
        # Validate TCP coordinates
        try:
            tcp_x = float(self.tcp_x.text().strip())
            tcp_y = float(self.tcp_y.text().strip())
            tcp_z = float(self.tcp_z.text().strip())
            tcp_rx = float(self.tcp_rx.text().strip())
            tcp_ry = float(self.tcp_ry.text().strip())
            tcp_rz = float(self.tcp_rz.text().strip())
        except ValueError:
            QMessageBox.warning(self, "Validation Error", "Please enter valid TCP coordinates (numbers only).")
            return
        
        # Check if at least one point is clicked
        if not self.clicked_points['left'] and not self.clicked_points['right']:
            QMessageBox.warning(self, "Validation Error", "Please click at least one point on either camera.")
            return
        
        # Check if frames are available
        if self.current_frame_left is None and self.current_frame_right is None:
            QMessageBox.warning(self, "Validation Error", "No camera frames available. Please ensure cameras are connected.")
            return
        
        # Generate timestamp for this record
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        
        # Create record directory
        record_dir = self.save_dir / f"{timestamp}_{point_name}"
        record_dir.mkdir(parents=True, exist_ok=True)
        
        # Prepare JSON data
        record_data = {
            "timestamp": timestamp,
            "point_name": point_name,
            "tcp_coordinates": {
                "x": tcp_x,
                "y": tcp_y,
                "z": tcp_z,
                "rx": tcp_rx,
                "ry": tcp_ry,
                "rz": tcp_rz
            },
            "clicked_camera": None,
            "pixel_coordinates": {
                "left": None,
                "right": None
            },
            "image_files": {
                "original_left": None,
                "original_right": None,
                "marked_left": None,
                "marked_right": None
            }
        }
        
        # Determine which camera was clicked (if only one has points, use that; otherwise use both)
        if self.clicked_points['left'] and not self.clicked_points['right']:
            record_data["clicked_camera"] = "left"
        elif self.clicked_points['right'] and not self.clicked_points['left']:
            record_data["clicked_camera"] = "right"
        elif self.clicked_points['left'] and self.clicked_points['right']:
            record_data["clicked_camera"] = "both"
        
        # Save left camera data
        if self.current_frame_left is not None:
            # Save original image
            original_left_path = record_dir / f"{timestamp}_original_left.jpg"
            cv2.imwrite(str(original_left_path), self.current_frame_left, [cv2.IMWRITE_JPEG_QUALITY, 100])
            record_data["image_files"]["original_left"] = str(original_left_path.relative_to(self.save_dir))
            
            # Save marked image if points exist
            if self.clicked_points['left']:
                marked_left_path = record_dir / f"{timestamp}_marked_left.jpg"
                cv2.imwrite(str(marked_left_path), self.marked_frame_left, [cv2.IMWRITE_JPEG_QUALITY, 100])
                record_data["image_files"]["marked_left"] = str(marked_left_path.relative_to(self.save_dir))
                # Save pixel coordinates (use the last clicked point, or all points)
                record_data["pixel_coordinates"]["left"] = self.clicked_points['left']
        
        # Save right camera data
        if self.current_frame_right is not None:
            # Save original image
            original_right_path = record_dir / f"{timestamp}_original_right.jpg"
            cv2.imwrite(str(original_right_path), self.current_frame_right, [cv2.IMWRITE_JPEG_QUALITY, 100])
            record_data["image_files"]["original_right"] = str(original_right_path.relative_to(self.save_dir))
            
            # Save marked image if points exist
            if self.clicked_points['right']:
                marked_right_path = record_dir / f"{timestamp}_marked_right.jpg"
                cv2.imwrite(str(marked_right_path), self.marked_frame_right, [cv2.IMWRITE_JPEG_QUALITY, 100])
                record_data["image_files"]["marked_right"] = str(marked_right_path.relative_to(self.save_dir))
                # Save pixel coordinates
                record_data["pixel_coordinates"]["right"] = self.clicked_points['right']
        
        # Append to JSON file
        try:
            # Read existing records if file exists
            if self.json_file.exists():
                with open(self.json_file, 'r', encoding='utf-8') as f:
                    records = json.load(f)
                    if not isinstance(records, list):
                        records = []
            else:
                records = []
            
            # Append new record
            records.append(record_data)
            
            # Write back to file
            with open(self.json_file, 'w', encoding='utf-8') as f:
                json.dump(records, f, indent=2, ensure_ascii=False)
            
            print(f"Data saved successfully to {record_dir}")
            print(f"JSON record appended to {self.json_file}")
            
            # Show success message
            QMessageBox.information(
                self,
                "Save Successful",
                f"Calibration data saved successfully!\n\n"
                f"Point name: {point_name}\n"
                f"Saved to: {record_dir}\n"
                f"JSON record appended to: {self.json_file}"
            )
            
            # Clear points after saving
            self.clear_points()
            
            # Clear input fields
            self.point_name_input.clear()
            self.tcp_x.clear()
            self.tcp_y.clear()
            self.tcp_z.clear()
            self.tcp_rx.clear()
            self.tcp_ry.clear()
            self.tcp_rz.clear()
            
            self.status_label.setText("Data saved successfully")
            
        except Exception as e:
            error_msg = f"Error saving JSON file: {str(e)}"
            print(error_msg)
            QMessageBox.critical(self, "Save Error", error_msg)
    
    def closeEvent(self, event):
        """Handle window close event"""
        # Stop video timer
        if hasattr(self, 'video_timer'):
            self.video_timer.stop()
        
        # Release cameras
        if self.cap_left is not None:
            self.cap_left.release()
        if self.cap_right is not None:
            self.cap_right.release()
        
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
    window = KeyPointsRecordGUI()
    window.show()
    
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
