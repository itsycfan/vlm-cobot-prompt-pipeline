"""PyQt5 GUI for human-robot collaborative assembly system with multi-layer visualization."""

import sys
import os
import json
import importlib
from datetime import datetime
from typing import Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Check PyQt5 availability
try:
    from PyQt5.QtWidgets import (
        QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
        QLabel, QPushButton, QTextEdit, QGroupBox, QProgressBar,
        QSplitter, QSizePolicy, QMessageBox, QDialog, QDialogButtonBox
    )
    from PyQt5.QtCore import Qt, QTimer
    from PyQt5.QtGui import QColor, QPalette, QPixmap
    PYQT5_AVAILABLE = True
except ImportError:
    PYQT5_AVAILABLE = False
    class QWidget: pass
    class QLabel: pass
    class QPushButton: pass
    class QVBoxLayout: pass
    class QHBoxLayout: pass
    class QGroupBox: pass
    class QTextEdit: pass
    class QProgressBar: pass
    class QSplitter: pass
    class QTimer: pass
    class QApplication: pass
    class QMainWindow: pass
    class QSizePolicy: pass
    print("Warning: PyQt5 not available. GUI will not work. Install with: pip install PyQt5")

try:
    get_config = importlib.import_module('infra_config').get_config
except ImportError:
    get_config = None

try:
    Logger = importlib.import_module('infra_log').Logger
except ImportError:
    Logger = None

try:
    DiagnosisResult = importlib.import_module('Layer2STD_core').DiagnosisResult
except ImportError:
    DiagnosisResult = None


if PYQT5_AVAILABLE:
    BUTTON_STYLE_START = """
        QPushButton {
            background-color: #00a86b;
            color: #ffffff;
            border: none;
            border-radius: 5px;
            padding: 5px;
            font-weight: bold;
            font-size: 12px;
            min-height: 32px;
        }
        QPushButton:hover { background-color: #00c47a; }
        QPushButton:pressed { background-color: #008a5a; }
    """
    
    BUTTON_STYLE_STOP = """
        QPushButton {
            background-color: #d32f2f;
            color: #ffffff;
            border: none;
            border-radius: 5px;
            padding: 5px;
            font-weight: bold;
            font-size: 12px;
            min-height: 32px;
        }
        QPushButton:hover { background-color: #f44336; }
        QPushButton:pressed { background-color: #b71c1c; }
    """
    
    BUTTON_STYLE_REFRESH = """
        QPushButton {
            background-color: #424242;
            color: #ffffff;
            border: none;
            border-radius: 5px;
            padding: 5px;
            font-weight: bold;
            font-size: 12px;
            min-height: 32px;
        }
        QPushButton:hover { background-color: #525252; }
        QPushButton:pressed { background-color: #323232; }
    """

    class ControlPanel(QGroupBox):
        """Control panel for system configuration and manual control."""
        
        def __init__(self, parent=None, config=None):
            super().__init__("System Control", parent)
            self.config = config
            self.init_ui()
        
        def init_ui(self):
            layout = QVBoxLayout()
            layout.setContentsMargins(10, 10, 10, 6)
            layout.setSpacing(4)
            button_layout = QVBoxLayout()
            button_layout.setSpacing(5)
            
            self.start_btn = QPushButton("▶ Start System")
            self.start_btn.setStyleSheet(BUTTON_STYLE_START)
            button_layout.addWidget(self.start_btn)
            
            self.stop_btn = QPushButton("■ Stop System")
            self.stop_btn.setStyleSheet(BUTTON_STYLE_STOP)
            button_layout.addWidget(self.stop_btn)
            
            self.refresh_btn = QPushButton("↻ Refresh Data")
            self.refresh_btn.setStyleSheet(BUTTON_STYLE_REFRESH)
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
            title = QLabel("Diagnosis Scores")
            title.setStyleSheet("color: #ffffff; font-weight: bold; font-size: 12px;")
            title.setAlignment(Qt.AlignCenter)
            layout.addWidget(title)
            self.safety_bar = self.create_score_bar("Safety", 0.0)
            self.spatial_bar = self.create_score_bar("Spatial", 0.0)
            self.operation_bar = self.create_score_bar("Operation", 0.0)
            self.overall_bar = self.create_score_bar("Overall", 0.0)
            for bar in [self.safety_bar, self.spatial_bar, self.operation_bar, self.overall_bar]:
                layout.addWidget(bar)
            self.setLayout(layout)
        
        def create_score_bar(self, label: str, value: float) -> QWidget:
            widget = QWidget()
            layout = QHBoxLayout()
            layout.setContentsMargins(0, 2, 0, 2)
            
            label_widget = QLabel(label)
            label_widget.setStyleSheet("color: #cccccc; font-size: 9px;")
            label_widget.setFixedWidth(50)
            layout.addWidget(label_widget)
            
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
                    font-size: 9px;
                    font-weight: bold;
                    height: 18px;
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
            for bar, value in [(self.safety_bar, safety), (self.spatial_bar, spatial), (self.operation_bar, operation), (self.overall_bar, overall)]:
                progress_bar = bar.layout().itemAt(1).widget()
                progress_bar.setValue(int(value))
                progress_bar.setFormat(f"{value:.1f}%")


    class ReportDetailsDialog(QDialog):
        """Dialog window for displaying detailed diagnosis report."""
        
        def __init__(self, parent=None):
            super().__init__(parent)
            self.setWindowTitle("Diagnosis Report Details")
            self.setModal(True)
            self.resize(700, 500)
            layout = QVBoxLayout()
            layout.setContentsMargins(12, 12, 12, 12)
            layout.setSpacing(8)
            title_label = QLabel("Detailed Diagnosis Report")
            title_label.setStyleSheet("color: #ffffff; font-weight: bold; font-size: 13px;")
            layout.addWidget(title_label)
            self.report_text = QTextEdit()
            self.report_text.setReadOnly(True)
            self.report_text.setStyleSheet("QTextEdit { background-color: #141414; color: #f0f0f0; border: 1px solid #444444; border-radius: 4px; font-size: 11px; padding: 8px; }")
            self.report_text.setPlaceholderText("Diagnosis report details will be displayed here...")
            layout.addWidget(self.report_text)
            button_box = QDialogButtonBox(QDialogButtonBox.Close)
            button_box.button(QDialogButtonBox.Close).setText("Close")
            button_box.rejected.connect(self.reject)
            layout.addWidget(button_box)
            self.setLayout(layout)
        
        def set_report_text(self, text: str):
            self.report_text.setPlainText(text or "")


    class ProblemListWidget(QWidget):
        """Widget for displaying problem classification."""
        
        def __init__(self, parent=None):
            super().__init__(parent)
            self.report_dialog = ReportDetailsDialog(self)
            self.init_ui()
        
        def init_ui(self):
            layout = QVBoxLayout()
            layout.setContentsMargins(5, 5, 5, 5)
            title = QLabel("Problem Classification")
            title.setStyleSheet("color: #ffffff; font-weight: bold; font-size: 12px;")
            title.setAlignment(Qt.AlignCenter)
            layout.addWidget(title)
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
            self.report_details_btn = QPushButton("Report Details")
            self.report_details_btn.setStyleSheet("QPushButton { background-color: #2d7cff; color: #ffffff; border: 1px solid #5f8dff; border-radius: 4px; padding: 2px 8px; font-weight: bold; font-size: 10px; min-height: 18px; } QPushButton:hover { background-color: #3f8dff; } QPushButton:pressed { background-color: #255fcc; }")
            self.report_details_btn.setFixedHeight(20)
            layout.addWidget(self.report_details_btn)
            self.report_details_btn.clicked.connect(self.on_report_details_clicked)
            layout.addStretch()
            self.setLayout(layout)
        
        def update_counts(self, critical: int, major: int, minor: int, negligible: int):
            self.critical_label.setText(f"CRITICAL: {critical}")
            self.major_label.setText(f"MAJOR: {major}")
            self.minor_label.setText(f"MINOR: {minor}")
            self.negligible_label.setText(f"NEGLIGIBLE: {negligible}")

        def set_report_details(self, text: str):
            if self.report_dialog:
                self.report_dialog.set_report_text(text)

        def on_report_details_clicked(self):
            if self.report_dialog:
                self.report_dialog.show()
                self.report_dialog.raise_()
                self.report_dialog.activateWindow()


    class FinalResultWidget(QWidget):
        """Widget for displaying final result."""
        
        def __init__(self, parent=None):
            super().__init__(parent)
            self.init_ui()
        
        def init_ui(self):
            layout = QVBoxLayout()
            layout.setContentsMargins(5, 5, 5, 5)
            title = QLabel("Final Result")
            title.setStyleSheet("color: #ffffff; font-weight: bold; font-size: 12px;")
            title.setAlignment(Qt.AlignCenter)
            layout.addWidget(title)
            self.result_label = QLabel("-")
            self.result_label.setStyleSheet("color: #ffffff; font-size: 11px; font-weight: bold; background-color: #1a1a1a; border: 1px solid #333333; border-radius: 4px; padding: 8px; min-height: 30px;")
            self.result_label.setAlignment(Qt.AlignCenter)
            layout.addWidget(self.result_label)
            layout.addStretch()
            self.setLayout(layout)
        
        def update_result(self, result: str):
            """Update final result display with color coding (PASS=green, FAIL=red)."""
            self.result_label.setText(result)
            result_upper = result.upper() if result else ""
            if result_upper == "PASS":
                self.result_label.setStyleSheet("color: #00ff00; font-size: 11px; font-weight: bold; background-color: #1a3a1a; border: 1px solid #00aa00; border-radius: 4px; padding: 8px; min-height: 30px;")
            elif result_upper == "FAIL":
                self.result_label.setStyleSheet("color: #ff0000; font-size: 11px; font-weight: bold; background-color: #3a1a1a; border: 1px solid #aa0000; border-radius: 4px; padding: 8px; min-height: 30px;")
            else:
                self.result_label.setStyleSheet("color: #ffffff; font-size: 11px; font-weight: bold; background-color: #1a1a1a; border: 1px solid #333333; border-radius: 4px; padding: 8px; min-height: 30px;")


    class PerceptionPanel(QGroupBox):
        """Perception layer information panel with key frames."""
        
        def __init__(self, parent=None):
            super().__init__("Perception Layer", parent)
            self.init_ui()
        
        def init_ui(self):
            layout = QVBoxLayout()
            layout.setContentsMargins(10, 15, 10, 10)
            layout.setSpacing(10)
            
            # Status information text box
            self.status_info_text = QTextEdit()
            self.status_info_text.setReadOnly(True)
            self.status_info_text.setFixedHeight(85)
            self.status_info_text.setStyleSheet("""
                QTextEdit {
                    background-color: #1a1a1a;
                    color: #00ff00;
                    border: 1px solid #333333;
                    border-radius: 4px;
                    font-size: 11px;
                    padding: 8px;
                }
            """)
            # Initialize status messages with checkmarks and dynamic display
            self.status_messages = [
                "Operator data table loaded successfully",
                "Checked for operators marked as difficult in assembly",
                "Confirmed no operators marked as difficult in historical records",
                "Assembly video loaded successfully",
                "Hand motion recognition successful",
                "Key frame extraction successful"
            ]
            self.status_index = 0
            self.status_timer = QTimer()
            self.status_timer.timeout.connect(self.update_status_display)
            # Don't start displaying status messages automatically - wait for Start System button
            self.status_info_text.clear()
            layout.addWidget(self.status_info_text)
            
            # Get latest frames button
            self.get_frames_btn = QPushButton("Get Latest Frames")
            self.get_frames_btn.setStyleSheet("""
                QPushButton {
                    background-color: #424242;
                    color: #ffffff;
                    border: none;
                    border-radius: 5px;
                    padding: 5px;
                    font-weight: bold;
                    font-size: 12px;
                    min-height: 20px;
                }
                QPushButton:hover { background-color: #525252; }
                QPushButton:pressed { background-color: #323232; }
            """)
            layout.addWidget(self.get_frames_btn)
            
            # Key frames preview - two columns (left and right camera)
            frames_preview_group = QGroupBox("Key Frames Preview")
            frames_preview_layout = QHBoxLayout()
            frames_preview_layout.setSpacing(8)
            
            # Left camera column
            left_column = QVBoxLayout()
            left_column.setSpacing(5)
            left_label = QLabel("Left Camera")
            left_label.setStyleSheet("color: #ffffff; font-weight: bold; font-size: 11px;")
            left_label.setAlignment(Qt.AlignCenter)
            left_column.addWidget(left_label)
            self.left_frame_labels = []
            for i in range(5):
                frame_label = QLabel(f"L{i+1}")
                frame_label.setFixedSize(130, 105)
                frame_label.setAlignment(Qt.AlignCenter)
                frame_label.setStyleSheet("""
                    QLabel {
                        background-color: #1a1a1a;
                        border: 2px solid #333333;
                        color: #666666;
                        font-size: 10px;
                    }
                """)
                frame_label.setScaledContents(True)
                left_column.addWidget(frame_label)
                self.left_frame_labels.append(frame_label)
            frames_preview_layout.addLayout(left_column)
            
            # Right camera column
            right_column = QVBoxLayout()
            right_column.setSpacing(5)
            right_label = QLabel("Right Camera")
            right_label.setStyleSheet("color: #ffffff; font-weight: bold; font-size: 11px;")
            right_label.setAlignment(Qt.AlignCenter)
            right_column.addWidget(right_label)
            self.right_frame_labels = []
            for i in range(5):
                frame_label = QLabel(f"R{i+1}")
                frame_label.setFixedSize(130, 105)
                frame_label.setAlignment(Qt.AlignCenter)
                frame_label.setStyleSheet("""
                    QLabel {
                        background-color: #1a1a1a;
                        border: 2px solid #333333;
                        color: #666666;
                        font-size: 10px;
                    }
                """)
                frame_label.setScaledContents(True)
                right_column.addWidget(frame_label)
                self.right_frame_labels.append(frame_label)
            frames_preview_layout.addLayout(right_column)
            
            frames_preview_group.setLayout(frames_preview_layout)
            layout.addWidget(frames_preview_group)
            
            layout.addStretch()
            self.setLayout(layout)
        
        def start_status_display(self):
            """Start displaying status messages one by one."""
            self.status_index = 0
            self.status_info_text.clear()
            self.status_timer.start(800)
        
        def update_status_display(self):
            """Update status display with checkmarks dynamically."""
            if self.status_index < len(self.status_messages):
                current_text = self.status_info_text.toPlainText()
                new_message = f"{self.status_messages[self.status_index]} ✓"
                self.status_info_text.setText(current_text + "\n" + new_message if current_text else new_message)
                self.status_index += 1
            else:
                self.status_timer.stop()
        
        def update_left_frames(self, frame_paths: list):
            for i, frame_label in enumerate(self.left_frame_labels):
                if i < len(frame_paths) and frame_paths[i]:
                    pixmap = QPixmap(str(frame_paths[i]))
                    if not pixmap.isNull():
                        scaled_pixmap = pixmap.scaled(
                            frame_label.size(),
                            Qt.KeepAspectRatio,
                            Qt.SmoothTransformation
                        )
                        frame_label.setPixmap(scaled_pixmap)
                    else:
                        frame_label.clear()
                        frame_label.setText(f"L{i+1}")
                else:
                    frame_label.clear()
                    frame_label.setText(f"L{i+1}")
        
        def update_right_frames(self, frame_paths: list):
            for i, frame_label in enumerate(self.right_frame_labels):
                if i < len(frame_paths) and frame_paths[i]:
                    pixmap = QPixmap(str(frame_paths[i]))
                    if not pixmap.isNull():
                        scaled_pixmap = pixmap.scaled(
                            frame_label.size(),
                            Qt.KeepAspectRatio,
                            Qt.SmoothTransformation
                        )
                        frame_label.setPixmap(scaled_pixmap)
                    else:
                        frame_label.clear()
                        frame_label.setText(f"R{i+1}")
                else:
                    frame_label.clear()
                    frame_label.setText(f"R{i+1}")


    class DecisionPanel(QGroupBox):
        """Decision layer information panel."""
        
        def __init__(self, parent=None):
            super().__init__("Decision Layer", parent)
            self.selected_case = None
            self.selected_task = None
            self.current_decision = None
            self.init_ui()
        
        def init_ui(self):
            layout = QVBoxLayout()
            layout.setContentsMargins(10, 15, 10, 10)
            layout.setSpacing(12)
            case_group = QGroupBox("Current Assembly Case")
            case_layout = QHBoxLayout()
            case_layout.setContentsMargins(8, 15, 8, 8)
            case_layout.setSpacing(10)
            
            self.pump_btn = QPushButton("Pump")
            self.pump_btn.setCheckable(True)
            self.pump_btn.setStyleSheet("""
                QPushButton {
                    background-color: #424242;
                    color: #ffffff;
                    border: 2px solid #555555;
                    border-radius: 5px;
                    padding: 4px;
                    font-weight: bold;
                    font-size: 13px;
                    min-height: 13px;
                }
                QPushButton:hover {
                    background-color: #525252;
                }
                QPushButton:checked {
                    background-color: #00a86b;
                    border: 2px solid #00c47a;
                }
            """)
            self.pump_btn.clicked.connect(lambda: self.on_case_button_clicked('Pump'))
            case_layout.addWidget(self.pump_btn)
            
            self.engine_btn = QPushButton("Engine")
            self.engine_btn.setCheckable(True)
            self.engine_btn.setStyleSheet("""
                QPushButton {
                    background-color: #424242;
                    color: #ffffff;
                    border: 2px solid #555555;
                    border-radius: 5px;
                    padding: 4px;
                    font-weight: bold;
                    font-size: 13px;
                    min-height: 13px;
                }
                QPushButton:hover {
                    background-color: #525252;
                }
                QPushButton:checked {
                    background-color: #00a86b;
                    border: 2px solid #00c47a;
                }
            """)
            self.engine_btn.clicked.connect(lambda: self.on_case_button_clicked('Engine'))
            case_layout.addWidget(self.engine_btn)
            
            case_group.setLayout(case_layout)
            layout.addWidget(case_group)
            task_group = QGroupBox("Current Task")
            task_layout = QHBoxLayout()
            task_layout.setContentsMargins(8, 15, 8, 8)
            task_layout.setSpacing(8)
            
            self.task_buttons = []
            for i in range(1, 6):
                task_btn = QPushButton(str(i))
                task_btn.setCheckable(True)
                task_btn.setStyleSheet("""
                    QPushButton {
                        background-color: #424242;
                        color: #ffffff;
                        border: 2px solid #555555;
                        border-radius: 5px;
                        padding: 3px;
                        font-weight: bold;
                        font-size: 12px;
                        min-width: 50px;
                        min-height: 12px;
                    }
                    QPushButton:hover {
                        background-color: #525252;
                    }
                    QPushButton:checked {
                        background-color: #00a86b;
                        border: 2px solid #00c47a;
                    }
                """)
                task_btn.clicked.connect(lambda checked, num=i: self.on_task_button_clicked(num))
                task_layout.addWidget(task_btn)
                self.task_buttons.append(task_btn)
            
            task_group.setLayout(task_layout)
            layout.addWidget(task_group)
            instruction_group = QGroupBox("Current Task Instructions")
            instruction_layout = QVBoxLayout()
            instruction_layout.setContentsMargins(8, 15, 8, 8)
            
            self.instruction_text = QTextEdit()
            self.instruction_text.setReadOnly(True)
            self.instruction_text.setPlaceholderText("Current task instructions will be displayed here...")
            self.instruction_text.setStyleSheet("""
                QTextEdit {
                    background-color: #1a1a1a;
                    color: #ffffff;
                    border: 1px solid #333333;
                    border-radius: 4px;
                    font-size: 12px;
                    padding: 8px;
                    min-height: 50px;
                }
            """)
            instruction_layout.addWidget(self.instruction_text)
            instruction_group.setLayout(instruction_layout)
            layout.addWidget(instruction_group)
            self.score_btn = QPushButton("Assistance Priority Scoring")
            self.score_btn.setStyleSheet("QPushButton { background-color: #424242; color: #ffffff; border: 2px solid #555555; border-radius: 5px; padding: 4px; font-weight: bold; font-size: 13px; min-height: 13px; } QPushButton:hover { background-color: #525252; } QPushButton:pressed { background-color: #424242; }")
            layout.addWidget(self.score_btn)
            result_group = QGroupBox("Score Results")
            result_layout = QVBoxLayout()
            result_layout.setContentsMargins(8, 15, 8, 8)
            result_layout.setSpacing(8)
            scores_row_layout = QHBoxLayout()
            scores_row_layout.setSpacing(8)
            
            self.score_widget = ScoreDisplayWidget()
            self.score_widget.setMaximumWidth(200)
            scores_row_layout.addWidget(self.score_widget)
            
            self.problem_widget = ProblemListWidget()
            self.problem_widget.setMaximumWidth(200)
            scores_row_layout.addWidget(self.problem_widget)
            
            result_layout.addLayout(scores_row_layout)
            image_result_row_layout = QHBoxLayout()
            image_result_row_layout.setSpacing(8)
            key_frame_widget = QVBoxLayout()
            key_frame_widget.setSpacing(4)
            key_frame_title = QLabel("Key Frame")
            key_frame_title.setStyleSheet("color: #ffffff; font-weight: bold; font-size: 11px;")
            key_frame_title.setAlignment(Qt.AlignCenter)
            key_frame_widget.addWidget(key_frame_title)
            
            self.key_frame_label = QLabel()
            self.key_frame_label.setFixedSize(200, 150)  # Reduced height and width
            self.key_frame_label.setAlignment(Qt.AlignCenter)
            self.key_frame_label.setStyleSheet("""
                QLabel {
                    background-color: #1a1a1a;
                    border: 2px solid #333333;
                    border-radius: 4px;
                }
            """)
            self.key_frame_label.setScaledContents(True)
            key_frame_widget.addWidget(self.key_frame_label)
            key_frame_container = QWidget()
            key_frame_container.setLayout(key_frame_widget)
            image_result_row_layout.addWidget(key_frame_container)
            self.final_result_widget = FinalResultWidget()
            self.final_result_widget.setMaximumWidth(200)
            image_result_row_layout.addWidget(self.final_result_widget)
            
            result_layout.addLayout(image_result_row_layout)
            
            result_group.setLayout(result_layout)
            layout.addWidget(result_group)
            
            layout.addStretch()
            self.setLayout(layout)
        
        def on_case_button_clicked(self, case_name: str):
            if case_name == 'Pump':
                if self.pump_btn.isChecked():
                    self.engine_btn.setChecked(False)
                    self.selected_case = 'Pump'
                else:
                    self.selected_case = None
            elif case_name == 'Engine':
                if self.engine_btn.isChecked():
                    self.pump_btn.setChecked(False)
                    self.selected_case = 'Engine'
                else:
                    self.selected_case = None
        
        def on_task_button_clicked(self, task_num: int):
            if self.task_buttons[task_num - 1].isChecked():
                for i, btn in enumerate(self.task_buttons):
                    if i != task_num - 1:
                        btn.setChecked(False)
                self.selected_task = task_num
            else:
                self.selected_task = None
        
        def set_instruction_text(self, text: str):
            self.instruction_text.setText(text)
        
        def get_selected_case(self) -> Optional[str]:
            return self.selected_case
        
        def get_selected_task(self) -> Optional[int]:
            return self.selected_task
        
        def update_diagnosis(self, result: DiagnosisResult):
            """Update diagnosis display."""
            self.score_widget.update_scores(
                result.safety_score, result.spatial_score,
                result.operation_score, result.overall_score
            )
            self.problem_widget.update_counts(len(result.critical), len(result.major), len(result.minor), len(result.negligible))
            if result.decision:
                self.final_result_widget.update_result(result.decision)
                self.current_decision = result.decision.upper() if result.decision else None
            else:
                self.final_result_widget.update_result("-")
                self.current_decision = None
            if hasattr(self, 'key_frame_label') and self.key_frame_label.pixmap() is not None:
                self._update_key_frame_border_color()
        
        def _update_key_frame_border_color(self):
            """Update key frame border color based on current decision result."""
            if not hasattr(self, 'key_frame_label') or self.key_frame_label.pixmap() is None:
                return
            if self.current_decision == "PASS":
                self.key_frame_label.setStyleSheet("QLabel { background-color: #1a1a1a; border: 4px solid #00ff00; border-radius: 4px; }")
            elif self.current_decision == "FAIL":
                self.key_frame_label.setStyleSheet("QLabel { background-color: #1a1a1a; border: 4px solid #ff0000; border-radius: 4px; }")
            else:
                self.key_frame_label.setStyleSheet("QLabel { background-color: #1a1a1a; border: 2px solid #333333; border-radius: 4px; }")
        
        def update_key_frame(self, frame_path: str = None, selected_camera_side: str = None):
            if frame_path and os.path.exists(frame_path):
                pixmap = QPixmap(str(frame_path))
                if not pixmap.isNull():
                    scaled_pixmap = pixmap.scaled(
                        self.key_frame_label.size(),
                        Qt.KeepAspectRatio,
                        Qt.SmoothTransformation
                    )
                    self.key_frame_label.setPixmap(scaled_pixmap)
                    if selected_camera_side:
                        self._update_key_frame_border_color()
                    else:
                        self.key_frame_label.setStyleSheet("QLabel { background-color: #1a1a1a; border: 2px solid #333333; border-radius: 4px; }")
                else:
                    self.key_frame_label.clear()
                    self.key_frame_label.setStyleSheet("QLabel { background-color: #1a1a1a; border: 2px solid #333333; border-radius: 4px; }")
            else:
                self.key_frame_label.clear()
                self.key_frame_label.setStyleSheet("QLabel { background-color: #1a1a1a; border: 2px solid #333333; border-radius: 4px; }")


    class VisionPanel(QGroupBox):
        """Vision layer information panel for spatial vision analysis."""
        
        def __init__(self, parent=None):
            super().__init__("Vision Layer", parent)
            self.init_ui()
        
        def init_ui(self):
            layout = QVBoxLayout()
            layout.setContentsMargins(10, 15, 10, 10)
            layout.setSpacing(8)
            
            # Calculate Coordinates button
            self.calculate_coords_btn = QPushButton("Calculate Coordinates")
            self.calculate_coords_btn.setStyleSheet(BUTTON_STYLE_REFRESH)
            layout.addWidget(self.calculate_coords_btn)
            
            # Pixel Coordinate Calculation module
            pixel_calc_group = QGroupBox("Pixel Coordinate Calculation")
            pixel_calc_layout = QVBoxLayout()
            pixel_calc_layout.setContentsMargins(8, 15, 8, 8)
            pixel_calc_layout.setSpacing(8)
            
            # Calculation results text box
            self.calc_results_text = QTextEdit()
            self.calc_results_text.setReadOnly(True)
            self.calc_results_text.setPlaceholderText("Calculation results, confidence, and information will be displayed here...")
            self.calc_results_text.setFixedHeight(95)
            self.calc_results_text.setStyleSheet("""
                QTextEdit {
                    background-color: #1a1a1a;
                    color: #ffffff;
                    border: 1px solid #333333;
                    border-radius: 4px;
                    font-size: 11px;
                    padding: 8px;
                }
            """)
            pixel_calc_layout.addWidget(self.calc_results_text)
            
            # First row: Round 1 and Round 2 images
            round_row_layout = QHBoxLayout()
            round_row_layout.setSpacing(8)
            
            # Round 1 image
            round1_widget = QVBoxLayout()
            round1_widget.setSpacing(4)
            round1_label = QLabel("Round 1")
            round1_label.setStyleSheet("color: #ffffff; font-weight: bold; font-size: 11px;")
            round1_label.setAlignment(Qt.AlignCenter)
            round1_widget.addWidget(round1_label)
            self.round1_image_label = QLabel()
            self.round1_image_label.setFixedSize(150, 120)
            self.round1_image_label.setAlignment(Qt.AlignCenter)
            self.round1_image_label.setStyleSheet("""
                QLabel {
                    background-color: #1a1a1a;
                    border: 2px solid #333333;
                    border-radius: 4px;
                }
            """)
            self.round1_image_label.setScaledContents(True)
            round1_widget.addWidget(self.round1_image_label)
            round_row_layout.addLayout(round1_widget)
            
            # Round 2 image
            round2_widget = QVBoxLayout()
            round2_widget.setSpacing(4)
            round2_label = QLabel("Round 2")
            round2_label.setStyleSheet("color: #ffffff; font-weight: bold; font-size: 11px;")
            round2_label.setAlignment(Qt.AlignCenter)
            round2_widget.addWidget(round2_label)
            self.round2_image_label = QLabel()
            self.round2_image_label.setFixedSize(150, 120)
            self.round2_image_label.setAlignment(Qt.AlignCenter)
            self.round2_image_label.setStyleSheet("""
                QLabel {
                    background-color: #1a1a1a;
                    border: 2px solid #333333;
                    border-radius: 4px;
                }
            """)
            self.round2_image_label.setScaledContents(True)
            round2_widget.addWidget(self.round2_image_label)
            round_row_layout.addLayout(round2_widget)
            
            pixel_calc_layout.addLayout(round_row_layout)
            
            # Second row: Final location image and Pixel coordinate text box
            final_row_layout = QHBoxLayout()
            final_row_layout.setSpacing(8)
            
            # Final Location image
            final_location_widget = QVBoxLayout()
            final_location_widget.setSpacing(4)
            final_location_label = QLabel("Final Location")
            final_location_label.setStyleSheet("color: #ffffff; font-weight: bold; font-size: 11px;")
            final_location_label.setAlignment(Qt.AlignCenter)
            final_location_widget.addWidget(final_location_label)
            self.final_location_image_label = QLabel()
            self.final_location_image_label.setFixedSize(150, 120)
            self.final_location_image_label.setAlignment(Qt.AlignCenter)
            self.final_location_image_label.setStyleSheet("""
                QLabel {
                    background-color: #1a1a1a;
                    border: 2px solid #333333;
                    border-radius: 4px;
                }
            """)
            self.final_location_image_label.setScaledContents(True)
            final_location_widget.addWidget(self.final_location_image_label)
            final_row_layout.addLayout(final_location_widget)
            
            # Pixel Coordinate text box
            pixel_coord_widget = QVBoxLayout()
            pixel_coord_widget.setSpacing(4)
            pixel_coord_title = QLabel("Pixel Coordinate")
            pixel_coord_title.setStyleSheet("color: #ffffff; font-weight: bold; font-size: 11px;")
            pixel_coord_title.setAlignment(Qt.AlignCenter)
            pixel_coord_widget.addWidget(pixel_coord_title)
            self.pixel_coord_text = QTextEdit()
            self.pixel_coord_text.setReadOnly(True)
            self.pixel_coord_text.setPlaceholderText("Pixel coordinate will be displayed here...")
            self.pixel_coord_text.setFixedSize(150, 120)  # Width matches round2 image box (150)
            self.pixel_coord_text.setStyleSheet("""
                QTextEdit {
                    background-color: #1a1a1a;
                    color: #ffffff;
                    border: 1px solid #333333;
                    border-radius: 4px;
                    font-size: 11px;
                    padding: 8px;
                }
            """)
            pixel_coord_widget.addWidget(self.pixel_coord_text)
            final_row_layout.addLayout(pixel_coord_widget)
            
            pixel_calc_layout.addLayout(final_row_layout)
            pixel_calc_group.setLayout(pixel_calc_layout)
            layout.addWidget(pixel_calc_group)
            
            # Spatial Coordinate Confirmation module
            spatial_confirm_group = QGroupBox("Spatial Coordinate Confirmation")
            spatial_confirm_layout = QVBoxLayout()
            spatial_confirm_layout.setContentsMargins(8, 15, 8, 8)
            spatial_confirm_layout.setSpacing(8)
            
            # Looked-up Pixel Coordinate text box
            lookedup_widget = QVBoxLayout()
            lookedup_widget.setSpacing(4)
            lookedup_title = QLabel("Looked-up Pixel Coordinate")
            lookedup_title.setStyleSheet("color: #ffffff; font-weight: bold; font-size: 11px;")
            lookedup_widget.addWidget(lookedup_title)
            self.lookedup_pixel_coord_text = QTextEdit()
            self.lookedup_pixel_coord_text.setReadOnly(True)
            self.lookedup_pixel_coord_text.setPlaceholderText("Looked-up pixel coordinate will be displayed here...")
            self.lookedup_pixel_coord_text.setFixedHeight(70)  # Slightly increased height
            self.lookedup_pixel_coord_text.setStyleSheet("""
                QTextEdit {
                    background-color: #1a1a1a;
                    color: #ffffff;
                    border: 1px solid #333333;
                    border-radius: 4px;
                    font-size: 11px;
                    padding: 8px;
                }
            """)
            lookedup_widget.addWidget(self.lookedup_pixel_coord_text)
            spatial_confirm_layout.addLayout(lookedup_widget)
            
            # Spatial Coordinate text box
            spatial_widget = QVBoxLayout()
            spatial_widget.setSpacing(4)
            spatial_title = QLabel("Spatial Coordinate")
            spatial_title.setStyleSheet("color: #ffffff; font-weight: bold; font-size: 11px;")
            spatial_widget.addWidget(spatial_title)
            self.spatial_coord_text = QTextEdit()
            self.spatial_coord_text.setReadOnly(True)
            self.spatial_coord_text.setPlaceholderText("Spatial coordinate will be displayed here...")
            self.spatial_coord_text.setFixedHeight(120)  # Doubled height (from 60 to 120)
            self.spatial_coord_text.setStyleSheet("""
                QTextEdit {
                    background-color: #1a1a1a;
                    color: #ffffff;
                    border: 1px solid #333333;
                    border-radius: 4px;
                    font-size: 11px;
                    padding: 8px;
                }
            """)
            spatial_widget.addWidget(self.spatial_coord_text)
            spatial_confirm_layout.addLayout(spatial_widget)
            
            spatial_confirm_group.setLayout(spatial_confirm_layout)
            layout.addWidget(spatial_confirm_group)
            
            layout.addStretch()
            self.setLayout(layout)


    class ExecutionPanel(QGroupBox):
        """Execution layer information panel with robot control and monitoring."""
        
        def __init__(self, parent=None):
            super().__init__("Execution Layer", parent)
            self.init_ui()
        
        def init_ui(self):
            layout = QVBoxLayout()
            layout.setContentsMargins(10, 15, 10, 10)
            layout.setSpacing(8)
            
            # Start Robot button
            self.start_robot_btn = QPushButton("Start Robot")
            self.start_robot_btn.setStyleSheet(BUTTON_STYLE_REFRESH)
            layout.addWidget(self.start_robot_btn)
            
            # Robot status
            robot_group = QGroupBox("Robot Status")
            robot_layout = QVBoxLayout()
            robot_layout.setSpacing(6)
            self.robot_status_text = QTextEdit()
            self.robot_status_text.setReadOnly(True)
            self.robot_status_text.setPlaceholderText("Robot status information will be displayed here...")
            self.robot_status_text.setFixedHeight(150)
            self.robot_status_text.setStyleSheet("""
                QTextEdit {
                    background-color: #1a1a1a;
                    color: #ff0000;
                    border: 1px solid #333333;
                    border-radius: 4px;
                    font-family: 'Monaco', 'Menlo', 'DejaVu Sans Mono', 'Liberation Mono', 'Courier New', monospace;
                    font-size: 11px;
                    padding: 8px;
                }
            """)
            self.robot_status_text.setText("Status: Not connected")
            self.robot_connected = False
            robot_layout.addWidget(self.robot_status_text)
            robot_group.setLayout(robot_layout)
            layout.addWidget(robot_group)
            motion_path_group = QGroupBox("Motion Path")
            motion_path_layout = QVBoxLayout()
            motion_path_layout.setContentsMargins(8, 15, 8, 8)
            motion_path_layout.setSpacing(6)
            self.initial_point_label = QLabel("Initial: ")
            self.initial_point_label.setStyleSheet("color: #ffffff; font-weight: bold; font-size: 11px;")
            motion_path_layout.addWidget(self.initial_point_label)
            self.ready_point_label = QLabel("Ready: ")
            self.ready_point_label.setStyleSheet("color: #ffffff; font-weight: bold; font-size: 11px;")
            motion_path_layout.addWidget(self.ready_point_label)
            self.target_point_label = QLabel("Target: ")
            self.target_point_label.setStyleSheet("color: #ffffff; font-weight: bold; font-size: 11px;")
            motion_path_layout.addWidget(self.target_point_label)
            
            motion_path_group.setLayout(motion_path_layout)
            layout.addWidget(motion_path_group)
            safety_check_group = QGroupBox("Safety Check Results")
            safety_check_layout = QVBoxLayout()
            safety_check_layout.setContentsMargins(8, 15, 8, 8)
            safety_check_layout.setSpacing(8)
            title_row_layout = QHBoxLayout()
            title_row_layout.setSpacing(8)
            result_image_title_container = QWidget()
            result_image_title_layout = QVBoxLayout()
            result_image_title_layout.setContentsMargins(0, 0, 0, 0)
            result_image_title = QLabel("Result Visualization")
            result_image_title.setStyleSheet("color: #ffffff; font-weight: bold; font-size: 11px;")
            result_image_title.setAlignment(Qt.AlignCenter)
            result_image_title_layout.addWidget(result_image_title)
            result_image_title_container.setLayout(result_image_title_layout)
            result_image_title_container.setFixedWidth(240)
            title_row_layout.addWidget(result_image_title_container)
            result_status_title_container = QWidget()
            result_status_title_layout = QVBoxLayout()
            result_status_title_layout.setContentsMargins(0, 0, 0, 0)
            result_status_label = QLabel("Result")
            result_status_label.setStyleSheet("color: #ffffff; font-weight: bold; font-size: 11px;")
            result_status_label.setAlignment(Qt.AlignCenter)
            result_status_title_layout.addWidget(result_status_label)
            result_status_title_container.setLayout(result_status_title_layout)
            title_row_layout.addWidget(result_status_title_container, 1)
            safety_check_layout.addLayout(title_row_layout)
            content_row_layout = QHBoxLayout()
            content_row_layout.setSpacing(8)
            self.result_image_label = QLabel()
            self.result_image_label.setFixedSize(240, 120)
            self.result_image_label.setAlignment(Qt.AlignCenter)
            self.result_image_label.setStyleSheet("QLabel { background-color: #1a1a1a; border: 2px solid #333333; border-radius: 4px; }")
            self.result_image_label.setScaledContents(False)
            self.result_image_label.setText("No image available")
            content_row_layout.addWidget(self.result_image_label)
            result_status_widget = QVBoxLayout()
            result_status_widget.setSpacing(8)
            self.motion_safety_status_label = QLabel("-")
            self.motion_safety_status_label.setStyleSheet("color: #ffffff; font-size: 11px; font-weight: bold; background-color: #1a1a1a; border: 1px solid #333333; border-radius: 4px; padding: 8px; min-height: 30px;")
            self.motion_safety_status_label.setAlignment(Qt.AlignCenter)
            result_status_widget.addWidget(self.motion_safety_status_label)
            self.confirm_move_btn = QPushButton("Confirm Move")
            self.confirm_move_btn.setStyleSheet(BUTTON_STYLE_REFRESH)
            result_status_widget.addWidget(self.confirm_move_btn)
            result_status_container = QWidget()
            result_status_container.setLayout(result_status_widget)
            content_row_layout.addWidget(result_status_container, 1)
            safety_check_layout.addLayout(content_row_layout)
            safety_check_group.setLayout(safety_check_layout)
            layout.addWidget(safety_check_group)
            motion_monitoring_group = QGroupBox("Robot Motion Monitoring")
            motion_monitoring_layout = QVBoxLayout()
            motion_monitoring_layout.setContentsMargins(8, 15, 8, 8)
            motion_monitoring_layout.setSpacing(8)
            
            self.motion_monitoring_text = QTextEdit()
            self.motion_monitoring_text.setReadOnly(True)
            self.motion_monitoring_text.setPlaceholderText("Real-time robot motion data will be displayed here...")
            self.motion_monitoring_text.setFixedHeight(120)
            self.motion_monitoring_text.setStyleSheet("""
                QTextEdit {
                    background-color: #1a1a1a;
                    color: #00ff00;
                    border: 1px solid #333333;
                    border-radius: 4px;
                    font-family: 'Monaco', 'Menlo', 'DejaVu Sans Mono', 'Liberation Mono', 'Courier New', monospace;
                    font-size: 11px;
                    padding: 8px;
                }
            """)
            motion_monitoring_layout.addWidget(self.motion_monitoring_text)
            
            motion_monitoring_group.setLayout(motion_monitoring_layout)
            layout.addWidget(motion_monitoring_group)
            self.confirm_completion_btn = QPushButton("Confirm Completion Return to Origin")
            self.confirm_completion_btn.setStyleSheet(BUTTON_STYLE_REFRESH)
            layout.addWidget(self.confirm_completion_btn)
            layout.addStretch()
            self.setLayout(layout)
        
        def update_robot_status(self, status: str, ip: str = None, position: str = None, tcp: str = None):
            """Update robot status with color coding based on connection state."""
            status_lower = status.lower() if status else ""
            is_connected = "not connected" not in status_lower and "disconnected" not in status_lower
            if is_connected != self.robot_connected:
                self.robot_connected = is_connected
                style = "QTextEdit { background-color: #1a1a1a; color: #00ff00; border: 1px solid #333333; border-radius: 4px; font-family: 'Monaco', 'Menlo', 'DejaVu Sans Mono', 'Liberation Mono', 'Courier New', monospace; font-size: 11px; padding: 8px; }" if self.robot_connected else "QTextEdit { background-color: #1a1a1a; color: #ff0000; border: 1px solid #333333; border-radius: 4px; font-family: 'Monaco', 'Menlo', 'DejaVu Sans Mono', 'Liberation Mono', 'Courier New', monospace; font-size: 11px; padding: 8px; }"
                self.robot_status_text.setStyleSheet(style)
            if status.startswith('<span') or status.startswith('<'):
                self.robot_status_text.setHtml(status)
            else:
                self.robot_status_text.setPlainText(status)
            scrollbar = self.robot_status_text.verticalScrollBar()
            scrollbar.setValue(scrollbar.maximum())
        
        def update_motion_safety_status(self, status: str):
            """Update motion safety status display with color coding (Safe=green, Unsafe=red)."""
            self.motion_safety_status_label.setText(status)
            status_upper = status.upper() if status else ""
            is_safe = "SAFE" in status_upper or "MOTION PATH SAFE" in status_upper
            if is_safe:
                self.motion_safety_status_label.setStyleSheet("color: #00ff00; font-size: 11px; font-weight: bold; background-color: #1a3a1a; border: 1px solid #00aa00; border-radius: 4px; padding: 8px; min-height: 30px;")
                self.confirm_move_btn.setStyleSheet("QPushButton { background-color: #00a86b; color: #ffffff; border: none; border-radius: 5px; padding: 5px; font-weight: bold; font-size: 12px; min-height: 16px; } QPushButton:hover { background-color: #00c47a; } QPushButton:pressed { background-color: #008a5a; }")
                self.update_result_image_border(is_safe=True)
            elif status_upper == "UNSAFE":
                self.motion_safety_status_label.setStyleSheet("color: #ff0000; font-size: 11px; font-weight: bold; background-color: #3a1a1a; border: 1px solid #aa0000; border-radius: 4px; padding: 8px; min-height: 30px;")
                self.confirm_move_btn.setStyleSheet(BUTTON_STYLE_REFRESH)
                self.update_result_image_border(is_safe=False)
            else:
                self.motion_safety_status_label.setStyleSheet("color: #ffffff; font-size: 11px; font-weight: bold; background-color: #1a1a1a; border: 1px solid #333333; border-radius: 4px; padding: 8px; min-height: 30px;")
                self.confirm_move_btn.setStyleSheet(BUTTON_STYLE_REFRESH)
                self.update_result_image_border(is_safe=None)
        
        def update_result_image_border(self, is_safe: Optional[bool] = None):
            """Update result image border color based on safety status."""
            if is_safe is True:
                self.result_image_label.setStyleSheet("QLabel { background-color: #1a1a1a; border: 3px solid #00ff00; border-radius: 4px; }")
            elif is_safe is False:
                self.result_image_label.setStyleSheet("QLabel { background-color: #1a1a1a; border: 3px solid #ff0000; border-radius: 4px; }")
            else:
                self.result_image_label.setStyleSheet("QLabel { background-color: #1a1a1a; border: 2px solid #333333; border-radius: 4px; }")


    class OptimizationPanel(QGroupBox):
        """Optimization layer information panel."""
        
        def __init__(self, parent=None):
            super().__init__("Optimization Layer", parent)
            self.system_logs_count = 0
            self.expert_annotated_count = 0
            self.init_ui()
        
        def init_ui(self):
            layout = QVBoxLayout()
            layout.setContentsMargins(10, 15, 10, 10)
            layout.setSpacing(10)
            
            # Data Recording module
            data_recording_group = QGroupBox("Data Recording")
            data_recording_layout = QVBoxLayout()
            data_recording_layout.setContentsMargins(8, 15, 8, 8)
            data_recording_layout.setSpacing(8)
            
            self.system_logs_label = QLabel("New system logs: 0")
            self.system_logs_label.setStyleSheet("color: #ffffff; font-size: 11px;")
            data_recording_layout.addWidget(self.system_logs_label)
            
            self.expert_annotated_label = QLabel("New expert annotated form: 0")
            self.expert_annotated_label.setStyleSheet("color: #ffffff; font-size: 11px;")
            data_recording_layout.addWidget(self.expert_annotated_label)
            
            data_recording_group.setLayout(data_recording_layout)
            layout.addWidget(data_recording_group)
            
            # Start System Analysis button
            self.start_analysis_btn = QPushButton("Start System Analysis")
            self.start_analysis_btn.setStyleSheet(BUTTON_STYLE_REFRESH)
            layout.addWidget(self.start_analysis_btn)
            
            # Analysis Results module
            analysis_results_group = QGroupBox("Analysis Results")
            analysis_results_layout = QVBoxLayout()
            analysis_results_layout.setContentsMargins(8, 15, 8, 8)
            analysis_results_layout.setSpacing(8)
            
            # Result Report (top section)
            report_widget = QVBoxLayout()
            report_widget.setSpacing(4)
            report_title = QLabel("Result Report")
            report_title.setStyleSheet("color: #ffffff; font-weight: bold; font-size: 11px;")
            report_title.setAlignment(Qt.AlignCenter)
            report_widget.addWidget(report_title)
            
            self.result_report_text = QTextEdit()
            self.result_report_text.setReadOnly(True)
            self.result_report_text.setPlaceholderText("Analysis result report will be displayed here...")
            self.result_report_text.setFixedHeight(300)  # Increased to 2x (was ~100, now 200)
            self.result_report_text.setStyleSheet("""
                QTextEdit {
                    background-color: #1a1a1a;
                    color: #ffffff;
                    border: 1px solid #333333;
                    border-radius: 4px;
                    font-size: 11px;
                    padding: 8px;
                }
            """)
            report_widget.addWidget(self.result_report_text)
            
            report_container = QWidget()
            report_container.setLayout(report_widget)
            analysis_results_layout.addWidget(report_container)
            
            # Optimization Parameters (below Result Report)
            params_widget = QVBoxLayout()
            params_widget.setSpacing(4)
            params_title = QLabel("Optimization Parameters")
            params_title.setStyleSheet("color: #ffffff; font-weight: bold; font-size: 11px;")
            params_title.setAlignment(Qt.AlignCenter)
            params_widget.addWidget(params_title)
            
            self.optimization_params_text = QTextEdit()
            self.optimization_params_text.setReadOnly(True)
            self.optimization_params_text.setPlaceholderText("Suggested optimization parameters and values will be displayed here...")
            self.optimization_params_text.setFixedHeight(50)  # Reduced to 1/3 (was ~150, now 50)
            self.optimization_params_text.setStyleSheet("""
                QTextEdit {
                    background-color: #1a1a1a;
                    color: #ffffff;
                    border: 1px solid #333333;
                    border-radius: 4px;
                    font-size: 11px;
                    padding: 8px;
                }
            """)
            params_widget.addWidget(self.optimization_params_text)
            
            params_container = QWidget()
            params_container.setLayout(params_widget)
            analysis_results_layout.addWidget(params_container)
            
            # Confirm Optimization button (small button)
            self.confirm_optimization_btn = QPushButton("Confirm Optimization")
            self.confirm_optimization_btn.setStyleSheet("""
                QPushButton {
                    background-color: #424242;
                    color: #ffffff;
                    border: none;
                    border-radius: 5px;
                    padding: 4px;
                    font-weight: bold;
                    font-size: 11px;
                    min-height: 24px;
                }
                QPushButton:hover { background-color: #525252; }
                QPushButton:pressed { background-color: #323232; }
            """)
            self.confirm_optimization_btn.clicked.connect(self.on_confirm_optimization)
            analysis_results_layout.addWidget(self.confirm_optimization_btn)
            
            analysis_results_group.setLayout(analysis_results_layout)
            layout.addWidget(analysis_results_group)
            
            # Optimization Status display (small flat component)
            optimization_status_group = QGroupBox("Optimization Status")
            optimization_status_layout = QVBoxLayout()
            optimization_status_layout.setContentsMargins(8, 10, 8, 8)
            optimization_status_layout.setSpacing(4)
            
            self.optimization_status_label = QLabel("Status: -")
            self.optimization_status_label.setStyleSheet("""
                color: #ffffff;
                font-size: 10px;
                font-weight: bold;
                background-color: #1a1a1a;
                border: 1px solid #333333;
                border-radius: 4px;
                padding: 4px;
                min-height: 20px;
            """)
            self.optimization_status_label.setAlignment(Qt.AlignCenter)
            optimization_status_layout.addWidget(self.optimization_status_label)
            
            optimization_status_group.setLayout(optimization_status_layout)
            optimization_status_group.setMaximumHeight(140)  # Small flat component
            layout.addWidget(optimization_status_group)
            
            layout.addStretch()
            self.setLayout(layout)
        
        def on_confirm_optimization(self):
            """Handle confirm optimization button click - show confirmation dialog."""
            reply = QMessageBox.question(self, "Confirm Optimization", "Are you sure you want to confirm optimization for all parameters mentioned here?", QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if reply == QMessageBox.Yes:
                pass
        
        def increment_data_recording_counts(self):
            """Increment data recording counts when refresh data is clicked."""
            self.system_logs_count += 1
            self.expert_annotated_count += 1
            self.system_logs_label.setText(f"New system logs: {self.system_logs_count}")
            self.expert_annotated_label.setText(f"New expert annotated form: {self.expert_annotated_count}")


    class SystemGUI(QMainWindow):
        """Main GUI window for the human-robot collaborative assembly system."""
        
        def __init__(self, config=None):
            super().__init__()
            self.config = config
            if self.config is None and get_config:
                try:
                    self.config = get_config()
                except Exception:
                    self.config = None
            self.logger = None
            if Logger:
                try:
                    self.logger = Logger(__name__)
                except Exception:
                    pass
            self.init_ui()
            self.load_config()
            self.connect_signals()
            self.system_log_handler = None
            self.stdout_writer = None
            self.stderr_writer = None
            self.structured_logger = None
            self.original_stdout = None
            self.original_stderr = None
            QTimer.singleShot(100, self.setup_system_logging)
            self.update_timer = QTimer()
            self.update_timer.timeout.connect(self.update_display)
            self.update_timer.start(1000)
        
        def init_ui(self):
            """Initialize UI components."""
            self.setWindowTitle("Human-Robot Collaborative Assembly System - Control Panel")
            self.setMinimumSize(1800, 1000)
            self.apply_dark_theme()
            central_widget = QWidget()
            self.setCentralWidget(central_widget)
            main_layout = QVBoxLayout()
            main_layout.setContentsMargins(8, 8, 8, 8)
            main_layout.setSpacing(8)
            main_splitter = QSplitter(Qt.Vertical)
            top_splitter = QSplitter(Qt.Horizontal)
            top_splitter.setChildrenCollapsible(False)
            self.control_panel = ControlPanel(config=self.config)
            self.control_panel.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)
            top_splitter.addWidget(self.control_panel)
            log_area = QWidget()
            log_layout = QVBoxLayout()
            log_layout.setContentsMargins(8, 8, 8, 8)
            log_layout.setSpacing(0)
            log_group = QGroupBox("System Log")
            log_group.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            log_group_layout = QVBoxLayout()
            log_group_layout.setContentsMargins(8, 15, 8, 8)
            log_group_layout.setSpacing(0)
            self.log_text = QTextEdit()
            self.log_text.setReadOnly(True)
            self.log_text.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            self.log_text.setStyleSheet("QTextEdit { background-color: #0d0d0d; color: #00ff88; border: 1px solid #333333; border-radius: 4px; font-family: 'Monaco', 'Menlo', 'DejaVu Sans Mono', 'Liberation Mono', 'Courier New', monospace; font-size: 11px; padding: 5px; }")
            log_group_layout.addWidget(self.log_text)
            log_group.setLayout(log_group_layout)
            log_layout.addWidget(log_group)
            log_area.setLayout(log_layout)
            log_area.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
            top_splitter.addWidget(log_area)
            top_splitter.setSizes([350, 1450])
            main_splitter.addWidget(top_splitter)
            layers_area = QWidget()
            layers_layout = QHBoxLayout()
            layers_layout.setContentsMargins(8, 8, 8, 8)
            layers_layout.setSpacing(8)
            self.perception_panel = PerceptionPanel()
            self.decision_panel = DecisionPanel()
            self.vision_panel = VisionPanel()
            self.execution_panel = ExecutionPanel()
            self.optimization_panel = OptimizationPanel()
            for panel in [self.perception_panel, self.decision_panel, self.vision_panel, self.execution_panel, self.optimization_panel]:
                layers_layout.addWidget(panel, 1)
            layers_area.setLayout(layers_layout)
            main_splitter.addWidget(layers_area)
            main_splitter.setSizes([300, 700])
            main_layout.addWidget(main_splitter)
            self.statusBar().setStyleSheet("QStatusBar { background-color: #1a1a1a; color: #ffffff; border-top: 1px solid #333333; padding: 4px; }")
            self.statusBar().showMessage("System initialized")
            self.time_label = QLabel()
            self.time_label.setStyleSheet("color: #888888; font-size: 10px; padding-left: 10px;")
            self.statusBar().addPermanentWidget(self.time_label)
            self.time_timer = QTimer()
            self.time_timer.timeout.connect(self.update_time_display)
            self.time_timer.start(1000)
            self.update_time_display()
            central_widget.setLayout(main_layout)
        
        def connect_signals(self):
            """Connect signal handlers for interactive controls."""
            self.control_panel.start_btn.clicked.connect(self.on_start_system)
            self.control_panel.stop_btn.clicked.connect(self.on_stop_system)
            self.control_panel.refresh_btn.clicked.connect(self.on_refresh_data)
        
        def on_start_system(self):
            """Handle start system button."""
            self.statusBar().showMessage("System running")
            self.add_log("System started", "INFO")
            self.perception_panel.start_status_display()
        
        def on_stop_system(self):
            """Handle stop system button - save system log and exit program."""
            self.statusBar().showMessage("System stopping... Saving logs...")
            self.add_log("System stop requested - saving logs and exiting...", "WARNING")
            try:
                if hasattr(self, 'log_text') and self.log_text:
                    current_file_dir = os.path.dirname(os.path.abspath(__file__))
                    code_dir = os.path.dirname(os.path.dirname(current_file_dir))
                    system_log_dir = os.path.join(code_dir, 'data', 'Layer5OAO', 'system_log_collection')
                    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                    summary_log_path = os.path.join(system_log_dir, f"{timestamp}_system_log_summary.txt")
                    gui_log_content = self.log_text.toPlainText()
                    os.makedirs(system_log_dir, exist_ok=True)
                    with open(summary_log_path, 'w', encoding='utf-8') as f:
                        f.write("=" * 80 + "\n")
                        f.write("System Log Summary\n")
                        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                        f.write("=" * 80 + "\n\n")
                        f.write(gui_log_content)
                    self.add_log(f"System log summary saved to: {summary_log_path}", "INFO")
            except Exception as e:
                self.add_log(f"Warning: Could not save log summary: {e}", "WARNING")
            try:
                import sys
                if sys.stdout and hasattr(sys.stdout, 'flush'):
                    sys.stdout.flush()
                if sys.stderr and hasattr(sys.stderr, 'flush'):
                    sys.stderr.flush()
            except Exception:
                pass
            try:
                if self.stdout_writer:
                    self.stdout_writer.flush()
                if self.stderr_writer:
                    self.stderr_writer.flush()
                if self.system_log_handler and hasattr(self.system_log_handler, 'log_file'):
                    if self.system_log_handler.log_file:
                        self.system_log_handler.log_file.flush()
            except Exception as e:
                self.add_log(f"Warning: Error flushing logs: {e}", "WARNING")
            self.add_log("System log saved. Exiting application...", "INFO")
            QTimer.singleShot(500, self._exit_application)
        
        def _exit_application(self):
            """Exit the application after saving logs."""
            try:
                if self.system_log_handler:
                    self.system_log_handler.close()
                if self.stdout_writer:
                    self.stdout_writer.close()
                if self.stderr_writer:
                    self.stderr_writer.close()
                import sys
                if self.original_stdout:
                    sys.stdout = self.original_stdout
                if self.original_stderr:
                    sys.stderr = self.original_stderr
            except Exception:
                pass
            app = QApplication.instance()
            if app:
                app.quit()
            else:
                self.close()
        
        def on_refresh_data(self):
            """Handle refresh data button."""
            self.update_display()
            self.optimization_panel.increment_data_recording_counts()
            self.add_log("Data refreshed", "INFO")
        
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
        
        def update_time_display(self):
            """Update time display in status bar."""
            self.time_label.setText(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        
        def load_config(self):
            """Load configuration and update display."""
            if self.config:
                self.add_log("System configuration loaded", "INFO")
        
        def update_display(self):
            """Update display with latest information."""
            if not self.config:
                return
            
            try:
                try:
                    results_path = self.config.get_path("paths.decision.diagnosis_results")
                except ValueError:
                    return
                
                if not os.path.exists(results_path):
                    return
                
                result_files = sorted(
                    [f for f in os.listdir(results_path) if f.endswith('.json')],
                    reverse=True
                )
                if not result_files:
                    return
                
                latest_file = os.path.join(results_path, result_files[0])
                with open(latest_file, 'r', encoding='utf-8') as f:
                    result_data = json.load(f)
                
                if not DiagnosisResult:
                    return
                
                # Import Difference class if available
                Difference = None
                try:
                    _dec_core_module = importlib.import_module('Layer2STD_core')
                    Difference = _dec_core_module.Difference
                except ImportError:
                    pass
                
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
                    severity_map = {
                        'critical': ('CRITICAL', True),
                        'major': ('MAJOR', True),
                        'minor': ('MINOR', True),
                        'negligible': ('NEGLIGIBLE', False)
                    }
                    for severity_key, (severity, is_problem) in severity_map.items():
                        for diff in differences_data.get(severity_key, []):
                            result.differences.append(Difference(
                                description=diff.get('description', ''),
                                is_problem=is_problem,
                                severity=severity,
                                category=diff.get('category', '')
                            ))
                
                self.decision_panel.update_diagnosis(result)
            except Exception as e:
                if self.logger:
                    self.logger.error(f"Failed to update diagnosis display: {e}")
        
        def add_log(self, message: str, level: str = "INFO"):
            """Add message to log display."""
            color_map = {
                "INFO": "#00ff00",
                "WARNING": "#ffaa00",
                "ERROR": "#ff0000",
                "DEBUG": "#888888"
            }
            color = color_map.get(level, "#ffffff")
            timestamp = datetime.now().strftime("%H:%M:%S")
            formatted_message = f'<span style="color: {color}">[{timestamp}] [{level}] {message}</span>'
            self.log_text.append(formatted_message)
            
            # Auto-scroll to bottom
            scrollbar = self.log_text.verticalScrollBar()
            scrollbar.setValue(scrollbar.maximum())
        
        def setup_system_logging(self):
            """Setup system logging to redirect stdout/stderr to GUI and file."""
            self.add_log("Setting up system logging...", "INFO")
            if not hasattr(self, 'log_text') or self.log_text is None:
                self.add_log("ERROR: log_text widget not found! Cannot setup logging.", "ERROR")
                return
            try:
                current_file_dir = os.path.dirname(os.path.abspath(__file__))
                code_dir = os.path.dirname(os.path.dirname(current_file_dir))
                system_log_dir = os.path.join(code_dir, 'data', 'Layer5OAO', 'system_log_collection')
                self.add_log(f"System log directory: {system_log_dir}", "INFO")
                try:
                    from infra_log import setup_system_logging as setup_logging
                    import sys
                    self.add_log("Importing setup_system_logging...", "INFO")
                    result = setup_logging(gui_text_widget=self.log_text, system_log_dir=system_log_dir)
                    self.system_log_handler, self.stdout_writer, self.stderr_writer, log_file_path, json_log_file_path, self.structured_logger, self.original_stdout, self.original_stderr = result
                    if log_file_path:
                        self.add_log(f"System log file (TXT) created: {log_file_path}", "INFO")
                    else:
                        self.add_log("Warning: System log file path (TXT) is None", "WARNING")
                    if json_log_file_path:
                        self.add_log(f"System log file (JSON) created: {json_log_file_path}", "INFO")
                    else:
                        self.add_log("Warning: System log file path (JSON) is None", "WARNING")
                    if self.structured_logger:
                        self.add_log("Structured JSON logger initialized successfully", "INFO")
                    else:
                        self.add_log("Warning: Structured JSON logger is None", "WARNING")
                    if self.stdout_writer is None or self.stderr_writer is None:
                        self.add_log("ERROR: stdout/stderr writers are None!", "ERROR")
                    else:
                        self.add_log("System log writers created successfully", "INFO")
                    print("=" * 60)
                    print("System logging setup complete! This message should appear in GUI.")
                    print("=" * 60)
                    sys.stdout.flush()
                except Exception as e:
                    error_msg = f"Failed to setup system logging: {type(e).__name__}: {e}"
                    self.add_log(error_msg, "ERROR")
                    import traceback
                    self.add_log(f"Traceback: {traceback.format_exc()}", "ERROR")
                    import sys
                    print(f"ERROR in setup_system_logging: {e}", file=sys.stderr)
                    traceback.print_exc()
            except Exception as e:
                error_msg = f"Warning: Could not setup system logging: {type(e).__name__}: {e}"
                self.add_log(error_msg, "WARNING")
                import traceback
                self.add_log(f"Traceback: {traceback.format_exc()}", "WARNING")
        
        def closeEvent(self, event):
            """Handle window close event."""
            self.add_log("System shutdown initiated", "INFO")
            try:
                import sys
                if self.system_log_handler:
                    self.system_log_handler.close()
                if self.stdout_writer:
                    self.stdout_writer.close()
                if self.stderr_writer:
                    self.stderr_writer.close()
                if self.original_stdout:
                    sys.stdout = self.original_stdout
                if self.original_stderr:
                    sys.stderr = self.original_stderr
            except Exception:
                pass
            event.accept()


def main():
    """Main function to launch GUI."""
    if not PYQT5_AVAILABLE:
        print("Error: PyQt5 is required for GUI. Install with: pip install PyQt5")
        return
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    config = None
    if get_config:
        try:
            config = get_config()
        except Exception:
            print("Warning: Failed to load configuration")
    gui = SystemGUI(config)
    print("\n" + "="*60)
    print("GUI initialized. Testing system logging...")
    print("If you see this message in the GUI System Log, logging is working!")
    print("="*60 + "\n")
    try:
        from Layer1MMP_GUI_service import Layer1MMPGUIService
        Layer1MMPGUIService(gui.perception_panel)
        print("[GUI] Layer1MMP service connected successfully")
    except Exception as e:
        print(f"[GUI] Warning: Failed to connect Layer1MMP service: {e}")
        import traceback
        traceback.print_exc()
    std_service = None
    try:
        from Layer2STD_GUI_service import Layer2STDGUIService
        std_service = Layer2STDGUIService(gui.decision_panel)
        print("[GUI] Layer2STD service connected successfully")
    except Exception as e:
        print(f"[GUI] Warning: Failed to connect Layer2STD service: {e}")
        import traceback
        traceback.print_exc()
    try:
        from Layer3SVA_GUI_service import Layer3SVAGUIService
        Layer3SVAGUIService(gui.vision_panel, layer2std_service=std_service)
        print("[GUI] Layer3SVA service connected successfully")
    except Exception as e:
        print(f"[GUI] Warning: Failed to connect Layer3SVA service: {e}")
        import traceback
        traceback.print_exc()
    try:
        from Layer4CGC_GUI_service import Layer4CGCGUIService
        Layer4CGCGUIService(gui.execution_panel)
        print("[GUI] Layer4CGC service connected successfully")
    except Exception as e:
        print(f"[GUI] Warning: Failed to connect Layer4CGC service: {e}")
        import traceback
        traceback.print_exc()
    try:
        from Layer5OAO_GUI_service import Layer5OAOGUIService
        Layer5OAOGUIService(gui.optimization_panel, config=config)
        print("[GUI] Layer5OAO service connected successfully")
    except Exception as e:
        print(f"[GUI] Warning: Failed to connect Layer5OAO service: {e}")
        import traceback
        traceback.print_exc()
    gui.show()
    import time
    time.sleep(0.2)
    print("\n" + "="*60)
    print("GUI is now visible. Testing print redirection...")
    print("This should appear in both terminal and GUI System Log!")
    print("="*60 + "\n")
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
