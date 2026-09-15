"""
GUI version of Frame Extractor Module.

This module provides a graphical user interface for the frame extractor,
allowing users to select videos and view processing results in real-time.
"""

import sys
import os
from pathlib import Path
import threading
import queue
import base64
from datetime import datetime
from typing import Optional, List

# Check PyQt5 availability
try:
    from PyQt5.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
        QLabel, QPushButton, QTextEdit, QComboBox, QGroupBox,
        QScrollArea, QSizePolicy, QSplitter
    )
    from PyQt5.QtCore import Qt, QTimer, pyqtSignal, QObject
    from PyQt5.QtGui import QColor, QPalette, QPixmap, QImage, QTextOption
    PYQT5_AVAILABLE = True
except ImportError:
    PYQT5_AVAILABLE = False
    print("Warning: PyQt5 not available. GUI will not work. Install with: pip install PyQt5")

# Import the frame extractor module
try:
    from Layer1MMP_frame_extractor import FrameExtractor, MATPLOTLIB_AVAILABLE
except ImportError:
    FrameExtractor = None
    MATPLOTLIB_AVAILABLE = False
    print("Warning: Could not import FrameExtractor")


if PYQT5_AVAILABLE:
    class TextWriter(QObject):
        """Writer class to redirect stdout/stderr to QTextEdit."""
        text_written = pyqtSignal(str)
        
        def __init__(self, text_widget):
            super().__init__()
            self.text_widget = text_widget
            self.text_written.connect(self.append_text)
        
        def write(self, text):
            if text.strip():  # Only emit non-empty text
                self.text_written.emit(text)
        
        def flush(self):
            pass
        
        def append_text(self, text):
            """Append text to the text widget."""
            self.text_widget.moveCursor(self.text_widget.textCursor().End)
            self.text_widget.insertPlainText(text)
            self.text_widget.moveCursor(self.text_widget.textCursor().End)
    
    class FrameExtractorGUI(QMainWindow):
        """GUI application for frame extractor."""
        
        def __init__(self):
            super().__init__()
            
            # Video path
            self.video_base_path = Path(
                "/Users/fanyuchen/Library/CloudStorage/OneDrive-PolitecnicodiTorino/"
                "Yuchen 2023-2026/11 VLM+Prompt+Cobot+Cams/code/data/Layer1MMP/raw_videos"
            )
            
            # Processing state
            self.is_processing = False
            self.current_video_path = None
            self.current_image_paths = []
            self.current_image_index = 0
            
            # Queue for thread-safe image path updates
            self.image_queue = queue.Queue()
            
            # Timer to check for new images
            self.image_timer = QTimer()
            self.image_timer.timeout.connect(self.process_image_queue)
            self.image_timer.start(100)  # Check every 100ms
            
            # Initialize frame extractor
            self.extractor = None
            if FrameExtractor:
                try:
                    self.extractor = FrameExtractor()
                except Exception as e:
                    print(f"Warning: Failed to initialize FrameExtractor: {e}")
            
            # Setup UI
            self.init_ui()
            
            # Load video list
            self.load_video_list()
            
            # Redirect stdout/stderr
            self.setup_log_redirect()
        
        def init_ui(self):
            """Initialize the user interface."""
            self.setWindowTitle("Frame Extractor - Video Processing GUI")
            self.setMinimumSize(1200, 800)
            
            # Apply dark theme
            self.apply_dark_theme()
            
            # Central widget
            central_widget = QWidget()
            self.setCentralWidget(central_widget)
            
            # Main layout
            main_layout = QVBoxLayout()
            main_layout.setContentsMargins(10, 10, 10, 10)
            main_layout.setSpacing(10)
            
            # Top frame: Video selection
            top_group = QGroupBox("Video Selection")
            top_layout = QHBoxLayout()
            top_layout.setContentsMargins(10, 15, 10, 10)
            
            top_layout.addWidget(QLabel("Select Video:"))
            
            self.video_combo = QComboBox()
            self.video_combo.setMinimumWidth(500)
            self.video_combo.currentTextChanged.connect(self.on_video_selected)
            top_layout.addWidget(self.video_combo, 1)
            
            self.process_btn = QPushButton("Process Video")
            self.process_btn.setStyleSheet("""
                QPushButton {
                    background-color: #00a86b;
                    color: #ffffff;
                    border: none;
                    border-radius: 5px;
                    padding: 8px 16px;
                    font-weight: bold;
                    font-size: 12px;
                    min-height: 32px;
                }
                QPushButton:hover { background-color: #00c47a; }
                QPushButton:pressed { background-color: #008a5a; }
                QPushButton:disabled { background-color: #555555; }
            """)
            self.process_btn.clicked.connect(self.process_video)
            top_layout.addWidget(self.process_btn)
            
            self.refresh_btn = QPushButton("Refresh List")
            self.refresh_btn.setStyleSheet("""
                QPushButton {
                    background-color: #424242;
                    color: #ffffff;
                    border: none;
                    border-radius: 5px;
                    padding: 8px 16px;
                    font-weight: bold;
                    font-size: 12px;
                    min-height: 32px;
                }
                QPushButton:hover { background-color: #525252; }
                QPushButton:pressed { background-color: #323232; }
            """)
            self.refresh_btn.clicked.connect(self.load_video_list)
            top_layout.addWidget(self.refresh_btn)
            
            top_group.setLayout(top_layout)
            main_layout.addWidget(top_group)
            
            # Main content area: Splitter for image and log
            main_splitter = QSplitter(Qt.Horizontal)
            
            # Left: Image display
            left_group = QGroupBox("Visualization Results")
            left_layout = QVBoxLayout()
            left_layout.setContentsMargins(10, 15, 10, 10)
            
            # Image display area with scroll
            scroll_area = QScrollArea()
            scroll_area.setWidgetResizable(True)
            scroll_area.setMinimumSize(600, 400)
            scroll_area.setStyleSheet("""
                QScrollArea {
                    background-color: #1a1a1a;
                    border: 1px solid #333333;
                    border-radius: 4px;
                }
            """)
            
            self.image_label = QLabel("No image loaded")
            self.image_label.setAlignment(Qt.AlignCenter)
            self.image_label.setStyleSheet("""
                QLabel {
                    background-color: #1a1a1a;
                    color: #666666;
                    font-size: 14px;
                }
            """)
            self.image_label.setMinimumSize(600, 400)
            scroll_area.setWidget(self.image_label)
            
            left_layout.addWidget(scroll_area, 1)
            
            # Image navigation
            nav_layout = QHBoxLayout()
            
            self.prev_btn = QPushButton("◀ Previous")
            self.prev_btn.setEnabled(False)
            self.prev_btn.setStyleSheet("""
                QPushButton {
                    background-color: #424242;
                    color: #ffffff;
                    border: none;
                    border-radius: 5px;
                    padding: 6px 12px;
                    font-size: 12px;
                }
                QPushButton:hover { background-color: #525252; }
                QPushButton:pressed { background-color: #323232; }
                QPushButton:disabled { background-color: #2a2a2a; color: #666666; }
            """)
            self.prev_btn.clicked.connect(self.show_previous_image)
            nav_layout.addWidget(self.prev_btn)
            
            self.image_info_label = QLabel("No image loaded")
            self.image_info_label.setStyleSheet("color: #ffffff; font-size: 11px;")
            self.image_info_label.setAlignment(Qt.AlignCenter)
            nav_layout.addWidget(self.image_info_label, 1)
            
            self.next_btn = QPushButton("Next ▶")
            self.next_btn.setEnabled(False)
            self.next_btn.setStyleSheet("""
                QPushButton {
                    background-color: #424242;
                    color: #ffffff;
                    border: none;
                    border-radius: 5px;
                    padding: 6px 12px;
                    font-size: 12px;
                }
                QPushButton:hover { background-color: #525252; }
                QPushButton:pressed { background-color: #323232; }
                QPushButton:disabled { background-color: #2a2a2a; color: #666666; }
            """)
            self.next_btn.clicked.connect(self.show_next_image)
            nav_layout.addWidget(self.next_btn)
            
            left_layout.addLayout(nav_layout)
            left_group.setLayout(left_layout)
            main_splitter.addWidget(left_group)
            
            # Right: Log output
            right_group = QGroupBox("Processing Log")
            right_layout = QVBoxLayout()
            right_layout.setContentsMargins(10, 15, 10, 10)
            
            self.log_text = QTextEdit()
            self.log_text.setReadOnly(True)
            # Enable word wrap
            self.log_text.setLineWrapMode(QTextEdit.WidgetWidth)
            self.log_text.setWordWrapMode(QTextOption.WrapAtWordBoundaryOrAnywhere)
            self.log_text.setStyleSheet("""
                QTextEdit {
                    background-color: #0d0d0d;
                    color: #00ff88;
                    border: 1px solid #333333;
                    border-radius: 4px;
                    font-family: 'Monaco', 'Menlo', 'DejaVu Sans Mono', 'Liberation Mono', 'Courier New', monospace;
                    font-size: 11px;
                    padding: 5px;
                }
            """)
            right_layout.addWidget(self.log_text)
            
            right_group.setLayout(right_layout)
            main_splitter.addWidget(right_group)
            
            # Set splitter sizes (60% image, 40% log)
            main_splitter.setSizes([600, 400])
            
            main_layout.addWidget(main_splitter, 1)
            central_widget.setLayout(main_layout)
        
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
        
        def setup_log_redirect(self):
            """Setup stdout/stderr redirection to log text widget."""
            self.stdout_writer = TextWriter(self.log_text)
            self.stderr_writer = TextWriter(self.log_text)
            
            # Save original stdout/stderr
            self.original_stdout = sys.stdout
            self.original_stderr = sys.stderr
            
            # Redirect
            sys.stdout = self.stdout_writer
            sys.stderr = self.stderr_writer
        
        def load_video_list(self):
            """Load list of video files from the base path."""
            video_files = []
            
            if self.video_base_path.exists():
                # Search recursively for video files
                for ext in ['*.mp4', '*.avi', '*.mov', '*.mkv']:
                    video_files.extend(self.video_base_path.rglob(ext))
            
            # Sort and format for display
            video_files = sorted(video_files)
            video_display = []
            self.video_paths = {}
            
            for video_path in video_files:
                # Create display name: relative path from base
                try:
                    rel_path = video_path.relative_to(self.video_base_path)
                    if rel_path.parent != Path('.'):
                        display_name = f"{rel_path.parent}/{video_path.name}"
                    else:
                        display_name = video_path.name
                except:
                    display_name = video_path.name
                
                video_display.append(display_name)
                self.video_paths[display_name] = str(video_path)
            
            # Update combobox
            self.video_combo.clear()
            self.video_combo.addItems(video_display)
            
            print(f"Loaded {len(video_files)} video files from: {self.video_base_path}")
        
        def on_video_selected(self, selected_name):
            """Handle video selection."""
            if selected_name and selected_name in self.video_paths:
                self.current_video_path = self.video_paths[selected_name]
                print(f"Selected video: {selected_name}")
                print(f"Full path: {self.current_video_path}")
        
        def process_video(self):
            """Start video processing in a separate thread."""
            if self.is_processing:
                print("Processing already in progress. Please wait...")
                return
            
            if not self.current_video_path:
                print("Please select a video first.")
                return
            
            if not Path(self.current_video_path).exists():
                print(f"Video file not found: {self.current_video_path}")
                return
            
            # Disable process button
            self.process_btn.setEnabled(False)
            self.is_processing = True
            
            # Clear previous images
            self.current_image_paths = []
            self.current_image_index = 0
            self.display_image(None)
            
            print("=" * 60)
            print("Starting video processing...")
            print("=" * 60)
            
            # Start processing in separate thread
            thread = threading.Thread(target=self.process_video_thread, daemon=True)
            thread.start()
        
        def process_video_thread(self):
            """Process video in background thread."""
            try:
                # Initialize extractor
                if self.extractor is None:
                    if FrameExtractor:
                        self.extractor = FrameExtractor()
                    else:
                        print("Error: FrameExtractor not available")
                        return
                
                video_path = Path(self.current_video_path)
                video_name = video_path.stem
                
                # Check if it's a stereo pair (left/right)
                is_left = "_left" in video_name.lower()
                is_right = "_right" in video_name.lower()
                
                if is_left or is_right:
                    # Find matching stereo video
                    base_name = video_name.replace("_left", "").replace("_right", "").replace("_Left", "").replace("_Right", "")
                    if is_left:
                        right_name = base_name + "_right"
                    else:
                        right_name = base_name + "_left"
                    
                    # Search for matching video
                    left_video = None
                    right_video = None
                    
                    if is_left:
                        left_video = str(video_path)
                        # Search for right video
                        for ext in ['.mp4', '.avi', '.mov', '.mkv']:
                            right_candidate = video_path.parent / f"{right_name}{ext}"
                            if right_candidate.exists():
                                right_video = str(right_candidate)
                                break
                    else:
                        right_video = str(video_path)
                        # Search for left video
                        for ext in ['.mp4', '.avi', '.mov', '.mkv']:
                            left_candidate = video_path.parent / f"{right_name.replace('_right', '_left')}{ext}"
                            if left_candidate.exists():
                                left_video = str(left_candidate)
                                break
                    
                    if left_video and right_video:
                        self.process_stereo_video(left_video, right_video, video_name)
                    else:
                        print(f"Warning: Could not find matching stereo video. Processing single video.")
                        self.process_single_video(str(video_path), video_name)
                else:
                    # Single video processing
                    self.process_single_video(str(video_path), video_name)
            
            except Exception as e:
                print(f"Error during processing: {e}")
                import traceback
                traceback.print_exc()
            finally:
                # Re-enable process button (thread-safe)
                self.image_queue.put(("ENABLE_BUTTON", None))
                self.is_processing = False
                print("\n" + "=" * 60)
                print("Processing completed!")
                print("=" * 60)
        
        def process_single_video(self, video_path, video_name):
            """Process a single video."""
            print(f"\nProcessing single video: {Path(video_path).name}")
            
            # Extract frames
            frames = self.extractor.extract(video_path, n_frames=self.extractor.key_frames_count)
            
            if not frames:
                print("No frames extracted.")
                return
            
            print(f"Extracted {len(frames)} frames")
            
            # Get output directory
            project_root = Path(__file__).resolve().parent.parent.parent
            output_dir = project_root / "data" / "Layer1MMP" / "extracted_frames"
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            folder_name = f"{timestamp}_{video_name}"
            video_dir = Path(output_dir) / folder_name
            video_dir.mkdir(parents=True, exist_ok=True)
            
            # Save frames
            saved_frames = []
            for frame in frames:
                frame_idx = frame['frame_idx']
                image_data = base64.b64decode(frame['image_base64'])
                frame_path = video_dir / f"frame_{frame_idx:04d}.jpg"
                
                with open(frame_path, 'wb') as f:
                    f.write(image_data)
                
                saved_frames.append(str(frame_path))
                print(f"Saved frame {frame_idx:04d} to {frame_path.name}")
            
            # Add all saved frames to image list (thread-safe via queue)
            for frame_path in saved_frames:
                self.image_queue.put(frame_path)
            
            # Generate visualizations
            if MATPLOTLIB_AVAILABLE:
                print("\nGenerating visualizations...")
                viz_paths = self.extractor.generate_visualizations(
                    video_path, frames, output_dir, video_name, add_timestamp=True
                )
                
                print(f"\nVisualization summary:")
                for viz_type, path in viz_paths.items():
                    if isinstance(path, list):
                        print(f"  - {viz_type}: {len(path)} images")
                        for p in path:
                            if Path(p).exists():
                                self.image_queue.put(str(p))
                    else:
                        print(f"  - {viz_type}: {Path(path).name if Path(path).exists() else 'NOT FOUND'}")
                        if Path(path).exists():
                            self.image_queue.put(str(path))
            
            print(f"Results saved to: {video_dir}")
        
        def process_stereo_video(self, left_video, right_video, video_name):
            """Process stereo video pair."""
            print(f"\nProcessing stereo video pair:")
            print(f"  Left: {Path(left_video).name}")
            print(f"  Right: {Path(right_video).name}")
            
            # Extract frames from both cameras
            left_frames = self.extractor.extract(left_video, n_frames=self.extractor.key_frames_count)
            right_frames = self.extractor.extract(right_video, n_frames=self.extractor.key_frames_count)
            
            if not left_frames and not right_frames:
                print("No frames extracted from either camera.")
                return
            
            print(f"Extracted {len(left_frames)} left frames, {len(right_frames)} right frames")
            
            # Get output directory
            project_root = Path(__file__).resolve().parent.parent.parent
            output_dir = project_root / "data" / "Layer1MMP" / "extracted_frames"
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            folder_name = f"{timestamp}_{video_name}"
            video_dir = Path(output_dir) / folder_name
            video_dir.mkdir(parents=True, exist_ok=True)
            
            # Save left camera frames
            saved_left_frames = []
            for frame in left_frames:
                frame_idx = frame['frame_idx']
                image_data = base64.b64decode(frame['image_base64'])
                frame_path = video_dir / f"frame_{frame_idx:04d}_left.jpg"
                
                with open(frame_path, 'wb') as f:
                    f.write(image_data)
                
                saved_left_frames.append(str(frame_path))
                print(f"Saved left frame {frame_idx:04d} to {frame_path.name}")
            
            # Save right camera frames
            saved_right_frames = []
            for frame in right_frames:
                frame_idx = frame['frame_idx']
                image_data = base64.b64decode(frame['image_base64'])
                frame_path = video_dir / f"frame_{frame_idx:04d}_right.jpg"
                
                with open(frame_path, 'wb') as f:
                    f.write(image_data)
                
                saved_right_frames.append(str(frame_path))
                print(f"Saved right frame {frame_idx:04d} to {frame_path.name}")
            
            # Add all saved frames to image list (thread-safe via queue)
            for frame_path in saved_left_frames + saved_right_frames:
                self.image_queue.put(frame_path)
            
            # Generate visualizations
            if MATPLOTLIB_AVAILABLE:
                print("\nGenerating stereo visualizations...")
                stereo_viz_paths = self.extractor.generate_stereo_visualizations(
                    left_video, right_video, left_frames, right_frames,
                    output_dir, video_name, add_timestamp=True
                )
                
                print(f"\nStereo visualization summary:")
                for viz_type, path in stereo_viz_paths.items():
                    if isinstance(path, list):
                        print(f"  - {viz_type}: {len(path)} images")
                        for p in path:
                            if Path(p).exists():
                                self.image_queue.put(str(p))
                    else:
                        print(f"  - {viz_type}: {Path(path).name if Path(path).exists() else 'NOT FOUND'}")
                        if Path(path).exists():
                            self.image_queue.put(str(path))
            
            print(f"Results saved to: {video_dir}")
        
        def process_image_queue(self):
            """Process queued image paths from background thread."""
            try:
                while True:
                    item = self.image_queue.get_nowait()
                    if isinstance(item, tuple) and item[0] == "ENABLE_BUTTON":
                        self.process_btn.setEnabled(True)
                    else:
                        self.add_image_to_list(item)
            except queue.Empty:
                pass
        
        def add_image_to_list(self, image_path):
            """Add image path to the display list."""
            # Verify the file exists before adding
            if not Path(image_path).exists():
                print(f"Warning: Image file does not exist: {image_path}")
                return
            
            if image_path not in self.current_image_paths:
                self.current_image_paths.append(image_path)
                print(f"Added image to list: {Path(image_path).name} (Total: {len(self.current_image_paths)})")
                
                # If this is the first image, display it
                if len(self.current_image_paths) == 1:
                    self.current_image_index = 0
                    self.display_image(image_path)
                    self.update_navigation_buttons()
                else:
                    # Update navigation buttons when new images are added
                    self.update_navigation_buttons()
        
        def display_image(self, image_path):
            """Display an image in the label."""
            if image_path is None or not Path(image_path).exists():
                self.image_label.setText("No image to display")
                self.image_label.setStyleSheet("""
                    QLabel {
                        background-color: #1a1a1a;
                        color: #666666;
                        font-size: 14px;
                    }
                """)
                self.image_info_label.setText("No image loaded")
                return
            
            try:
                # Load image
                pixmap = QPixmap(str(image_path))
                
                if pixmap.isNull():
                    self.image_label.setText(f"Error loading image: {image_path}")
                    return
                
                # Scale image to fit label while maintaining aspect ratio
                scaled_pixmap = pixmap.scaled(
                    self.image_label.size(),
                    Qt.KeepAspectRatio,
                    Qt.SmoothTransformation
                )
                
                self.image_label.setPixmap(scaled_pixmap)
                self.image_label.setStyleSheet("""
                    QLabel {
                        background-color: #1a1a1a;
                    }
                """)
                
                # Update info label
                image_name = Path(image_path).name
                self.image_info_label.setText(
                    f"Image {self.current_image_index + 1}/{len(self.current_image_paths)}: {image_name}"
                )
            
            except Exception as e:
                self.image_label.setText(f"Error loading image: {e}")
                print(f"Error displaying image {image_path}: {e}")
        
        def show_next_image(self):
            """Show next image in the list."""
            if self.current_image_paths and self.current_image_index < len(self.current_image_paths) - 1:
                self.current_image_index += 1
                self.display_image(self.current_image_paths[self.current_image_index])
                self.update_navigation_buttons()
        
        def show_previous_image(self):
            """Show previous image in the list."""
            if self.current_image_paths and self.current_image_index > 0:
                self.current_image_index -= 1
                self.display_image(self.current_image_paths[self.current_image_index])
                self.update_navigation_buttons()
        
        def update_navigation_buttons(self):
            """Update navigation button states."""
            has_images = len(self.current_image_paths) > 0
            can_go_prev = has_images and self.current_image_index > 0
            can_go_next = has_images and self.current_image_index < len(self.current_image_paths) - 1
            
            self.prev_btn.setEnabled(can_go_prev)
            self.next_btn.setEnabled(can_go_next)
        
        def closeEvent(self, event):
            """Handle window close event."""
            # Restore stdout/stderr
            if hasattr(self, 'original_stdout'):
                sys.stdout = self.original_stdout
            if hasattr(self, 'original_stderr'):
                sys.stderr = self.original_stderr
            
            event.accept()


def main():
    """Main entry point for GUI application."""
    if not PYQT5_AVAILABLE:
        print("Error: PyQt5 is required for GUI. Install with: pip install PyQt5")
        return
    
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    
    gui = FrameExtractorGUI()
    gui.show()
    
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
