"""
System logging module for human-robot collaborative assembly framework.

This module provides comprehensive logging capabilities including:
- Runtime logs (general operations) - TXT format
- Error logs (exceptions and failures) - TXT format
- Performance metrics (CSV format for time series analysis)
- Structured system logs (JSON format) with task_id, layer performance, and metadata

The module now supports dual logging:
1. TXT logs: Human-readable text logs for debugging and monitoring
2. JSON logs: Structured logs for optimization analysis and automated processing

Usage example:
    # Setup logging (returns structured_logger)
    handler, stdout_writer, stderr_writer, txt_path, json_path, structured_logger, orig_stdout, orig_stderr = setup_system_logging(
        gui_text_widget=log_widget,
        system_log_dir=log_directory
    )
    
    # Start a task
    structured_logger.start_task(
        task_id="task_20251218_001",
        task_type="assembly",
        metadata={"operator": "operator_1", "case": "Pump"}
    )
    
    # Log decision layer results
    structured_logger.log_decision_layer({
        "decision": "PASS",
        "scores": {
            "safety_score": 88.0,
            "spatial_score": 72.0,
            "operation_score": 90.0,
            "overall_score": 83.3
        },
        "processing_time_seconds": 3.2
    })
    
    # Log performance metric
    structured_logger.log_performance_metric(
        metric_name="localization_confidence",
        value=0.85,
        layer="vision"
    )
    
    # End task
    structured_logger.end_task(success=True, total_processing_time_seconds=20.6)
    
    # Or use global getter
    from infra_log import get_structured_logger
    logger = get_structured_logger()
    if logger:
        logger.log_vision_layer({...})
"""

import logging
import os
import sys
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional
import csv
from logging.handlers import RotatingFileHandler
from io import TextIOWrapper
from threading import Lock

# Ensure local imports work when run as a script
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import config module (circular import handled by lazy loading)
try:
    import importlib
    _config_module = importlib.import_module('infra_config')
    get_config = _config_module.get_config
except ImportError:
    get_config = None


class SystemLogHandler(logging.Handler):
    """
    Custom logging handler that outputs to GUI text widget and file.
    
    This handler captures log messages and:
    1. Displays them in the GUI System Log text widget
    2. Saves them to a system log file with timestamp
    """
    
    def __init__(self, gui_text_widget=None, log_file_path=None):
        """
        Initialize system log handler.
        
        Args:
            gui_text_widget: QTextEdit widget to display logs (optional)
            log_file_path: Path to system log file (optional)
        """
        super().__init__()
        self.gui_text_widget = gui_text_widget
        self.log_file_path = log_file_path
        self.log_lock = Lock()
        
        # Open log file for appending if path provided
        self.log_file = None
        if self.log_file_path:
            try:
                os.makedirs(os.path.dirname(self.log_file_path), exist_ok=True)
                self.log_file = open(self.log_file_path, 'a', encoding='utf-8')
            except Exception:
                self.log_file = None
        
        # Set formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        self.setFormatter(formatter)
    
    def emit(self, record):
        """Emit a log record to GUI and file."""
        try:
            msg = self.format(record)
            
            # Write to file
            if self.log_file:
                try:
                    with self.log_lock:
                        self.log_file.write(msg + '\n')
                        self.log_file.flush()
                except Exception:
                    pass
            
            # Write to GUI
            if self.gui_text_widget:
                try:
                    # Determine color based on log level
                    level = record.levelname
                    if level == 'ERROR':
                        color = '#ff0000'
                    elif level == 'WARNING':
                        color = '#ffaa00'
                    elif level == 'INFO':
                        color = '#00ff00'
                    elif level == 'DEBUG':
                        color = '#888888'
                    else:
                        color = '#ffffff'
                    
                    timestamp = datetime.now().strftime("%H:%M:%S")
                    # Use the formatted message (msg) which includes all formatting
                    formatted_msg = f'<span style="color: {color}">[{timestamp}] [{level}] {msg}</span>'
                    
                    # Direct append (we're in main thread during setup)
                    self._append_to_gui(formatted_msg)
                except Exception:
                    pass
        except Exception:
            self.handleError(record)
    
    def _append_to_gui(self, formatted_msg):
        """Append formatted message to GUI widget (thread-safe)."""
        try:
            if self.gui_text_widget:
                self.gui_text_widget.append(formatted_msg)
                # Auto-scroll to bottom
                scrollbar = self.gui_text_widget.verticalScrollBar()
                if scrollbar:
                    scrollbar.setValue(scrollbar.maximum())
        except Exception:
            pass
    
    def _scroll_to_bottom(self):
        """Scroll GUI text widget to bottom."""
        try:
            if self.gui_text_widget:
                scrollbar = self.gui_text_widget.verticalScrollBar()
                if scrollbar:
                    scrollbar.setValue(scrollbar.maximum())
        except Exception:
            pass
    
    def close(self):
        """Close the log file."""
        if self.log_file:
            try:
                self.log_file.close()
            except Exception:
                pass
        super().close()


class StructuredSystemLogger:
    """
    Structured JSON logger for system events and performance metrics.
    
    Maintains a JSON log file with structured data including:
    - Task information (task_id, session_id, timestamp)
    - Layer-specific logs (decision, vision, execution)
    - Performance metrics
    - System metadata
    """
    
    def __init__(self, json_log_file_path=None):
        """
        Initialize structured system logger.
        
        Args:
            json_log_file_path: Path to JSON log file (optional)
        """
        self.json_log_file_path = json_log_file_path
        self.log_lock = Lock()
        self.current_task_data = {}
        
        # Initialize JSON log file with empty structure if path provided
        if self.json_log_file_path:
            try:
                os.makedirs(os.path.dirname(self.json_log_file_path), exist_ok=True)
                # Initialize with empty structure if file doesn't exist
                if not os.path.exists(self.json_log_file_path):
                    self._initialize_json_log()
            except Exception:
                self.json_log_file_path = None
    
    def _initialize_json_log(self):
        """Initialize JSON log file with base structure."""
        try:
            initial_data = {
                "session_id": self._generate_session_id(),
                "session_start": datetime.now().isoformat(),
                "tasks": []
            }
            with open(self.json_log_file_path, 'w', encoding='utf-8') as f:
                json.dump(initial_data, f, indent=2, ensure_ascii=False)
        except Exception:
            pass
    
    def _generate_session_id(self) -> str:
        """Generate a unique session ID."""
        return f"session_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    
    def start_task(self, task_id: str, task_type: str = "", metadata: Optional[Dict[str, Any]] = None):
        """
        Start logging a new task.
        
        Args:
            task_id: Unique task identifier
            task_type: Type of task (optional)
            metadata: Additional task metadata (optional)
        """
        if not self.json_log_file_path:
            return
        
        self.current_task_data = {
            "task_id": task_id,
            "timestamp": datetime.now().isoformat(),
            "task_type": task_type,
            "task_start": datetime.now().isoformat(),
            "decision_layer_log": {},
            "vision_layer_log": {},
            "execution_layer_log": {},
            "system_metadata": {
                "config_snapshot": metadata or {}
            }
        }
    
    def log_decision_layer(self, decision_data: Dict[str, Any]):
        """
        Log decision layer (Layer2STD) results.
        
        Args:
            decision_data: Dictionary containing decision layer information:
                - diagnosis_result_file: str
                - decision: str (PASS/FAIL)
                - scores: dict with safety_score, spatial_score, operation_score, overall_score
                - differences: dict with critical_count, major_count, etc.
                - processing_time_seconds: float
                - key_frames_used: int
                - ref_frames_used: int
                - reference_video: str
        """
        if not self.json_log_file_path or not self.current_task_data:
            return
        
        self.current_task_data["decision_layer_log"] = {
            **decision_data,
            "timestamp": datetime.now().isoformat()
        }
        self._save_current_task()
    
    def log_vision_layer(self, vision_data: Dict[str, Any]):
        """
        Log vision layer (Layer3SVA) results.
        
        Args:
            vision_data: Dictionary containing vision layer information:
                - localization_result_file: str
                - localization_success: bool
                - large_grid_selected: dict with row, col, confidence
                - subgrid_selected: dict with row, col, confidence
                - final_pixel_coordinates: dict with x, y
                - combined_confidence: float
                - vlm_inference_runs: int
                - localization_time_seconds: float
                - part_type: str
                - viewpoint: str
                - lighting_condition: str
                - large_grid_count: int
                - subgrid_size: int
        """
        if not self.json_log_file_path or not self.current_task_data:
            return
        
        self.current_task_data["vision_layer_log"] = {
            **vision_data,
            "timestamp": datetime.now().isoformat()
        }
        self._save_current_task()
    
    def log_execution_layer(self, execution_data: Dict[str, Any]):
        """
        Log execution layer (Layer4CGC) results.
        
        Args:
            execution_data: Dictionary containing execution layer information:
                - path_planning_result_file: str
                - execution_success: bool
                - execution_time_seconds: float
                - path_waypoints_count: int
                - motion_parameters: dict
                - joint_statistics: dict
                - safety_events: dict
                - realtime_data_file: str
        """
        if not self.json_log_file_path or not self.current_task_data:
            return
        
        self.current_task_data["execution_layer_log"] = {
            **execution_data,
            "timestamp": datetime.now().isoformat()
        }
        self._save_current_task()
    
    def log_performance_metric(self, metric_name: str, value: float, layer: str = "", metadata: Optional[Dict[str, Any]] = None):
        """
        Log a performance metric.
        
        Args:
            metric_name: Name of the metric
            value: Metric value
            layer: Layer name (decision, vision, execution)
            metadata: Additional metadata
        """
        if not self.json_log_file_path or not self.current_task_data:
            return
        
        if "performance_metrics" not in self.current_task_data["system_metadata"]:
            self.current_task_data["system_metadata"]["performance_metrics"] = []
        
        metric_entry = {
            "metric_name": metric_name,
            "value": value,
            "layer": layer,
            "timestamp": datetime.now().isoformat()
        }
        if metadata:
            metric_entry["metadata"] = metadata
        
        self.current_task_data["system_metadata"]["performance_metrics"].append(metric_entry)
        self._save_current_task()
    
    def end_task(self, success: bool = True, total_processing_time_seconds: Optional[float] = None):
        """
        End current task logging.
        
        Args:
            success: Whether task completed successfully
            total_processing_time_seconds: Total processing time for the task
        """
        if not self.json_log_file_path or not self.current_task_data:
            return
        
        self.current_task_data["task_end"] = datetime.now().isoformat()
        self.current_task_data["task_success"] = success
        
        if total_processing_time_seconds is not None:
            self.current_task_data["system_metadata"]["total_processing_time_seconds"] = total_processing_time_seconds
        else:
            # Calculate from timestamps if available
            if "task_start" in self.current_task_data:
                start_time = datetime.fromisoformat(self.current_task_data["task_start"])
                end_time = datetime.now()
                total_time = (end_time - start_time).total_seconds()
                self.current_task_data["system_metadata"]["total_processing_time_seconds"] = total_time
        
        self._save_current_task()
        self.current_task_data = {}
    
    def _save_current_task(self):
        """Save current task data to JSON log file."""
        if not self.json_log_file_path or not self.current_task_data:
            return
        
        try:
            with self.log_lock:
                # Read existing data
                if os.path.exists(self.json_log_file_path):
                    with open(self.json_log_file_path, 'r', encoding='utf-8') as f:
                        try:
                            log_data = json.load(f)
                        except (json.JSONDecodeError, ValueError):
                            log_data = {
                                "session_id": self._generate_session_id(),
                                "session_start": datetime.now().isoformat(),
                                "tasks": []
                            }
                else:
                    log_data = {
                        "session_id": self._generate_session_id(),
                        "session_start": datetime.now().isoformat(),
                        "tasks": []
                    }
                
                # Update or append current task
                task_id = self.current_task_data.get("task_id")
                if task_id:
                    # Check if task already exists
                    task_index = None
                    for i, task in enumerate(log_data.get("tasks", [])):
                        if task.get("task_id") == task_id:
                            task_index = i
                            break
                    
                    if task_index is not None:
                        # Update existing task
                        log_data["tasks"][task_index] = self.current_task_data.copy()
                    else:
                        # Append new task
                        if "tasks" not in log_data:
                            log_data["tasks"] = []
                        log_data["tasks"].append(self.current_task_data.copy())
                
                # Write back to file
                with open(self.json_log_file_path, 'w', encoding='utf-8') as f:
                    json.dump(log_data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            # Silently fail to avoid disrupting main logging
            pass
    
    def get_current_task_data(self) -> Dict[str, Any]:
        """Get current task data (for external access)."""
        return self.current_task_data.copy() if self.current_task_data else {}


class SystemLogWriter:
    """
    Custom writer class to redirect stdout/stderr to GUI and file.
    
    This class captures print() statements and writes them to:
    1. GUI System Log text widget
    2. System log file
    """
    
    def __init__(self, gui_text_widget=None, log_file_path=None, original_stream=None):
        """
        Initialize system log writer.
        
        Args:
            gui_text_widget: QTextEdit widget to display logs (optional)
            log_file_path: Path to system log file (optional)
            original_stream: Original stream (stdout or stderr) to also write to
        """
        self.gui_text_widget = gui_text_widget
        self.log_file_path = log_file_path
        self.original_stream = original_stream
        self.log_lock = Lock()
        
        # Open log file for appending if path provided
        self.log_file = None
        if self.log_file_path:
            try:
                os.makedirs(os.path.dirname(self.log_file_path), exist_ok=True)
                self.log_file = open(self.log_file_path, 'a', encoding='utf-8')
            except Exception:
                self.log_file = None
    
    def write(self, text):
        """Write text to GUI, file, and original stream."""
        if not text:  # Skip empty text
            return
        
        # Write to original stream (terminal)
        if self.original_stream:
            try:
                self.original_stream.write(text)
                self.original_stream.flush()
            except Exception:
                pass
        
        # Write to file with timestamp
        if self.log_file:
            try:
                with self.log_lock:
                    # Handle multi-line text and add timestamp to each line
                    lines = text.rstrip().split('\n')
                    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    for line in lines:
                        if line.strip():  # Only write non-empty lines
                            timestamped_line = f"[{timestamp}] {line}\n"
                            self.log_file.write(timestamped_line)
                    self.log_file.flush()
            except Exception:
                pass
        
        # Write to GUI (only if text has content after stripping)
        if self.gui_text_widget and text.strip():
            try:
                # Direct append - we're in main thread
                self._append_to_gui(text)
            except Exception as e:
                # If GUI update fails, at least we've written to file and terminal
                pass
    
    def _append_to_gui(self, text):
        """Append text to GUI widget (thread-safe)."""
        try:
            if self.gui_text_widget and text:
                # Handle multi-line text
                lines = text.rstrip().split('\n')
                timestamp = datetime.now().strftime("%H:%M:%S")
                for line in lines:
                    if line.strip():  # Only append non-empty lines
                        formatted_msg = f'<span style="color: #00ff88">[{timestamp}] {line}</span>'
                        self.gui_text_widget.append(formatted_msg)
                
                # Auto-scroll to bottom
                scrollbar = self.gui_text_widget.verticalScrollBar()
                if scrollbar:
                    scrollbar.setValue(scrollbar.maximum())
        except Exception:
            pass
    
    def flush(self):
        """Flush all streams."""
        if self.original_stream:
            try:
                self.original_stream.flush()
            except Exception:
                pass
        if self.log_file:
            try:
                self.log_file.flush()
            except Exception:
                pass
    
    def close(self):
        """Close the log file."""
        if self.log_file:
            try:
                self.log_file.close()
            except Exception:
                pass


def setup_system_logging(gui_text_widget=None, system_log_dir=None):
    """
    Setup system logging to redirect stdout/stderr to GUI and file.
    Also creates structured JSON logger for performance metrics.
    
    Args:
        gui_text_widget: QTextEdit widget to display logs (optional)
        system_log_dir: Directory to save system log files (optional)
        
    Returns:
        Tuple of (SystemLogHandler, SystemLogWriter for stdout, SystemLogWriter for stderr, 
                 log_file_path, json_log_file_path, structured_logger, original_stdout, original_stderr)
    """
    # Save original stdout/stderr for restoration
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    
    # Generate system log file paths with timestamp
    log_file_path = None
    json_log_file_path = None
    if system_log_dir:
        try:
            os.makedirs(system_log_dir, exist_ok=True)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            log_file_path = os.path.join(system_log_dir, f"{timestamp}_system_log.txt")
            json_log_file_path = os.path.join(system_log_dir, f"{timestamp}_system_log.json")
        except Exception:
            log_file_path = None
            json_log_file_path = None
    
    # Create structured JSON logger
    structured_logger = StructuredSystemLogger(json_log_file_path=json_log_file_path)
    
    # Set global structured logger instance
    set_structured_logger(structured_logger)
    
    # Create system log handler for logging module
    system_handler = SystemLogHandler(gui_text_widget=gui_text_widget, log_file_path=log_file_path)
    system_handler.setLevel(logging.INFO)
    
    # Create system log writers for stdout/stderr
    stdout_writer = SystemLogWriter(
        gui_text_widget=gui_text_widget,
        log_file_path=log_file_path,
        original_stream=original_stdout
    )
    stderr_writer = SystemLogWriter(
        gui_text_widget=gui_text_widget,
        log_file_path=log_file_path,
        original_stream=original_stderr
    )
    
    # Redirect stdout and stderr
    sys.stdout = stdout_writer
    sys.stderr = stderr_writer
    
    # Add handler to root logger
    root_logger = logging.getLogger()
    root_logger.addHandler(system_handler)
    root_logger.setLevel(logging.INFO)
    
    return system_handler, stdout_writer, stderr_writer, log_file_path, json_log_file_path, structured_logger, original_stdout, original_stderr


class Logger:
    """
    Unified logging system for the assembly framework.
    
    Supports structured logging with metadata, automatic log rotation,
    and performance metrics tracking.
    """
    
    def __init__(self, name: str, config: Optional[Any] = None):
        """
        Initialize logger instance.
        
        Args:
            name: Logger name (typically __name__ of the calling module)
            config: Config instance to read logging parameters from.
                   If None, tries to use global config, otherwise uses default values.
        """
        self.name = name
        self.config = config
        
        # Try to get global config if not provided
        if self.config is None and get_config is not None:
            try:
                self.config = get_config()
            except Exception:
                self.config = None
        
        # Get base data directory path (relative to code directory)
        # All data files are in the data folder at the same level as code directory
        # infra_log.py is in code/, data/ is also in code/
        current_file_dir = Path(__file__).parent.parent  # code/ directory
        data_dir = current_file_dir / "data"
        
        # Get configuration values with defaults
        # Try to get from config first, then use defaults
        if self.config:
            try:
                self.log_dir = self.config.get_path("paths.logs.base")
            except Exception:
                self.log_dir = str(data_dir / "logs")
            
            self.log_level = self.config.get("logging.log_level", "INFO")
            self.max_bytes = self.config.get("logging.max_bytes", 10 * 1024 * 1024)  # 10MB
            self.backup_count = self.config.get("logging.backup_count", 5)
            
            # Generate dated filename for performance metrics
            dated_perf_filename = self._get_dated_filename("performance_metrics.csv")
            try:
                perf_dir = self.config.get_path("paths.logs.performance_metrics")
                self.performance_metrics_file = os.path.join(perf_dir, dated_perf_filename)
            except Exception:
                self.performance_metrics_file = str(data_dir / "logs" / dated_perf_filename)
        else:
            # Fallback to defaults
            default_log_dir = str(data_dir / "logs")
            dated_perf_filename = self._get_dated_filename("performance_metrics.csv")
            default_perf_file = str(data_dir / "logs" / dated_perf_filename)
            
            self.log_dir = default_log_dir
            self.log_level = "INFO"
            self.max_bytes = 10 * 1024 * 1024  # 10MB
            self.backup_count = 5
            self.performance_metrics_file = default_perf_file
        
        # Ensure log directory exists
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(os.path.dirname(self.performance_metrics_file) or ".", exist_ok=True)
        
        # Initialize Python logger
        self.logger = logging.getLogger(name)
        self.logger.setLevel(getattr(logging, self.log_level.upper()))
        
        # Avoid duplicate handlers
        if not self.logger.handlers:
            self._setup_handlers()
    
    def _get_config(self, key: str, default: Any) -> Any:
        """Get configuration value, return default if config unavailable."""
        if self.config is None:
            return default
        try:
            return self.config.get(key, default)
        except Exception:
            return default
    
    def _setup_handlers(self) -> None:
        """Setup file handlers for runtime and error logs."""
        # Runtime log handler with dated filename
        dated_runtime_filename = self._get_dated_filename("runtime.log")
        runtime_log_path = os.path.join(self.log_dir, dated_runtime_filename)
        runtime_handler = RotatingFileHandler(
            runtime_log_path,
            maxBytes=self.max_bytes,
            backupCount=self.backup_count,
            encoding='utf-8'
        )
        runtime_handler.setLevel(logging.DEBUG)
        
        # Error log handler with dated filename
        dated_error_filename = self._get_dated_filename("error.log")
        error_log_path = os.path.join(self.log_dir, dated_error_filename)
        error_handler = RotatingFileHandler(
            error_log_path,
            maxBytes=self.max_bytes,
            backupCount=self.backup_count,
            encoding='utf-8'
        )
        error_handler.setLevel(logging.ERROR)
        
        # Console handler for development
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        # Formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        
        runtime_handler.setFormatter(formatter)
        error_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        self.logger.addHandler(runtime_handler)
        self.logger.addHandler(error_handler)
        self.logger.addHandler(console_handler)
    
    def _format_message(self, message: str, metadata: Optional[Dict[str, Any]] = None) -> str:
        """
        Format log message with optional metadata.
        
        Args:
            message: Base log message
            metadata: Optional dictionary of additional data
            
        Returns:
            Formatted message string
        """
        if metadata:
            try:
                metadata_str = json.dumps(metadata, ensure_ascii=False, default=str)
                return f"{message} | Metadata: {metadata_str}"
            except Exception:
                return f"{message} | Metadata: <serialization_error>"
        return message
    
    def _timestamp(self) -> str:
        """Get current timestamp in ISO format."""
        return datetime.utcnow().strftime('%Y-%m-%dT%H:%M:%SZ')
    
    def _get_dated_filename(self, base_filename: str) -> str:
        """
        Generate filename with date and time prefix (precise to seconds).
        Uses ISO 8601-like format: YYYYMMDD_HHMMSS
        
        Args:
            base_filename: Base filename (e.g., "runtime.log", "performance_metrics.csv")
            
        Returns:
            Filename with date and time prefix (e.g., "20251118_143045_runtime.log")
        """
        datetime_str = datetime.now().strftime('%Y%m%d_%H%M%S')
        name, ext = os.path.splitext(base_filename)
        return f"{datetime_str}_{name}{ext}"
    
    def info(self, message: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        """
        Log informational message.
        
        Args:
            message: Log message
            metadata: Optional structured data dictionary
        """
        formatted_msg = self._format_message(message, metadata)
        self.logger.info(formatted_msg)
    
    def error(self, message: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        """
        Log error message.
        
        Args:
            message: Error message
            metadata: Optional structured data dictionary
        """
        formatted_msg = self._format_message(message, metadata)
        self.logger.error(formatted_msg)
    
    def warning(self, message: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        """
        Log warning message.
        
        Args:
            message: Warning message
            metadata: Optional structured data dictionary
        """
        formatted_msg = self._format_message(message, metadata)
        self.logger.warning(formatted_msg)
    
    def debug(self, message: str, metadata: Optional[Dict[str, Any]] = None) -> None:
        """
        Log debug message.
        
        Args:
            message: Debug message
            metadata: Optional structured data dictionary
        """
        formatted_msg = self._format_message(message, metadata)
        self.logger.debug(formatted_msg)
    
    def log_operation(
        self, 
        operation: str, 
        status: str, 
        input_data: Optional[Dict[str, Any]] = None,
        output_data: Optional[Dict[str, Any]] = None,
        duration_ms: Optional[float] = None
    ) -> None:
        """
        Log operation with input/output data.
        
        Args:
            operation: Operation name
            status: "success" or "failure"
            input_data: Optional input data dictionary
            output_data: Optional output data dictionary
            duration_ms: Optional operation duration in milliseconds
        """
        metadata = {
            "operation": operation,
            "status": status,
            "timestamp": self._timestamp()
        }
        
        if input_data is not None:
            metadata["input"] = input_data
        if output_data is not None:
            metadata["output"] = output_data
        if duration_ms is not None:
            metadata["duration_ms"] = duration_ms
        
        if status == "success":
            self.info(f"Operation completed: {operation}", metadata)
        else:
            self.error(f"Operation failed: {operation}", metadata)
    
    def log_parameter_adjustment(
        self,
        parameter_name: str,
        old_value: Any,
        new_value: Any,
        reason: str,
        module: str
    ) -> None:
        """
        Log parameter adjustment for Online Adaptation.
        
        Args:
            parameter_name: Name of the adjusted parameter
            old_value: Previous parameter value
            new_value: New parameter value
            reason: Reason for adjustment
            module: Module name (e.g., "decision", "execution")
        """
        metadata = {
            "parameter_name": parameter_name,
            "old_value": old_value,
            "new_value": new_value,
            "reason": reason,
            "module": module,
            "timestamp": self._timestamp()
        }
        
        self.info(f"Parameter adjusted: {parameter_name}", metadata)
    
    def log_performance_metric(
        self,
        metric_name: str,
        value: float,
        metadata: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Log performance metric to CSV file.
        
        Args:
            metric_name: Name of the performance metric
            value: Metric value
            metadata: Optional additional context data
        """
        timestamp = self._timestamp()
        
        # Use dated filename for performance metrics (update daily)
        dated_perf_filename = self._get_dated_filename("performance_metrics.csv")
        perf_file_path = os.path.join(self.log_dir, dated_perf_filename)
        
        # Write to CSV
        file_exists = os.path.exists(perf_file_path)
        
        try:
            with open(perf_file_path, 'a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                
                # Write header if file is new
                if not file_exists:
                    writer.writerow(['timestamp', 'metric_name', 'value', 'metadata'])
                
                # Serialize metadata to JSON string
                metadata_str = json.dumps(metadata, ensure_ascii=False, default=str) if metadata else ""
                
                writer.writerow([timestamp, metric_name, value, metadata_str])
        except Exception as e:
            self.error(f"Failed to write performance metric: {e}", {
                "metric_name": metric_name,
                "value": value
            })
        
        # Also log to regular log
        log_metadata = {"metric_name": metric_name, "value": value}
        if metadata:
            log_metadata.update(metadata)
        self.info(f"Performance metric recorded: {metric_name}", log_metadata)
    
    def log_diagnosis_result(
        self,
        diagnosis_result: Dict[str, Any]
    ) -> None:
        """
        Log decision layer diagnosis result.
        
        Args:
            diagnosis_result: Diagnosis result dictionary with status, scores, issues, etc.
        """
        self.info("Diagnosis result", diagnosis_result)
    
    def log_localization_result(
        self,
        localization_result: Dict[str, Any]
    ) -> None:
        """
        Log execution layer localization result.
        
        Args:
            localization_result: Localization result dictionary with bbox, coordinates, confidence, etc.
        """
        self.info("Localization result", localization_result)
    
    def log_online_adaptation_event(
        self,
        event_type: str,
        description: str,
        data: Optional[Dict[str, Any]] = None
    ) -> None:
        """
        Log Online Adaptation event.
        
        Args:
            event_type: Type of adaptation event (e.g., "parameter_adjustment", "feedback_collection")
            description: Event description
            data: Optional event data
        """
        metadata = {
            "event_type": event_type,
            "description": description,
            "timestamp": self._timestamp()
        }
        if data:
            metadata.update(data)
        
        self.info(f"Online Adaptation: {event_type}", metadata)


# Global structured logger instance (set by setup_system_logging)
_global_structured_logger = None

def get_structured_logger() -> Optional[StructuredSystemLogger]:
    """
    Get the global structured logger instance.
    
    Returns:
        StructuredSystemLogger instance, or None if not initialized
    """
    return _global_structured_logger

def set_structured_logger(logger: StructuredSystemLogger):
    """
    Set the global structured logger instance.
    
    Args:
        logger: StructuredSystemLogger instance
    """
    global _global_structured_logger
    _global_structured_logger = logger


def main():
    """
    Test function for Logger module.
    Demonstrates all logging capabilities.
    """
    print("=" * 60)
    print("Testing Logger Module")
    print("=" * 60)
    
    # Initialize logger
    logger = Logger(__name__)
    print(f"\n✓ Logger initialized")
    print(f"  Log directory: {logger.log_dir}")
    print(f"  Performance metrics file: {logger.performance_metrics_file}")
    
    # Test basic logging
    print("\n1. Testing basic logging methods...")
    logger.info("This is an info message", {"test_key": "test_value"})
    logger.warning("This is a warning message", {"warning_type": "test"})
    logger.debug("This is a debug message", {"debug_level": 1})
    print("  ✓ Basic logging methods tested")
    
    # Test error logging
    print("\n2. Testing error logging...")
    try:
        raise ValueError("Test error for logging")
    except Exception as e:
        logger.error(f"Caught test error: {e}", {"error_type": type(e).__name__})
    print("  ✓ Error logging tested")
    
    # Test operation logging
    print("\n3. Testing operation logging...")
    logger.log_operation(
        operation="test_operation",
        status="success",
        input_data={"input_param": "test_input"},
        output_data={"output_result": "test_output"},
        duration_ms=123.45
    )
    logger.log_operation(
        operation="failed_operation",
        status="failure",
        input_data={"input_param": "test_input"},
        duration_ms=50.0
    )
    print("  ✓ Operation logging tested")
    
    # Test performance metrics
    print("\n4. Testing performance metrics logging...")
    logger.log_performance_metric(
        "test_accuracy",
        0.95,
        {"test_set": "test_data", "model": "test_model"}
    )
    logger.log_performance_metric(
        "test_latency_ms",
        123.5,
        {"operation": "test_operation"}
    )
    print("  ✓ Performance metrics logging tested")
    
    # Test diagnosis result logging
    print("\n5. Testing diagnosis result logging...")
    diagnosis_result = {
        "status": "PASS",
        "safety_score": 0.95,
        "spatial_score": 0.88,
        "operation_score": 0.92,
        "overall_score": 0.90,
        "issues": [],
        "timestamp": logger._timestamp()
    }
    logger.log_diagnosis_result(diagnosis_result)
    print("  ✓ Diagnosis result logging tested")
    
    # Test localization result logging
    print("\n6. Testing localization result logging...")
    localization_result = {
        "status": "success",
        "coarse_bbox": [100, 200, 300, 400],
        "fine_coordinates": [150.5, 250.3, 350.1],
        "confidence": 0.92,
        "timestamp": logger._timestamp()
    }
    logger.log_localization_result(localization_result)
    print("  ✓ Localization result logging tested")
    
    # Test parameter adjustment logging
    print("\n7. Testing parameter adjustment logging...")
    logger.log_parameter_adjustment(
        parameter_name="CRITICAL_THRESHOLD",
        old_value=0.8,
        new_value=0.75,
        reason="High false positive rate detected",
        module="decision"
    )
    print("  ✓ Parameter adjustment logging tested")
    
    # Test online adaptation event logging
    print("\n8. Testing online adaptation event logging...")
    logger.log_online_adaptation_event(
        event_type="parameter_adjustment",
        description="Adjusted decision layer thresholds based on feedback",
        data={"tasks_analyzed": 15, "improvement": "5%"}
    )
    print("  ✓ Online adaptation event logging tested")
    
    print("\n" + "=" * 60)
    print("All tests completed successfully!")
    print("=" * 60)
    print(f"\nCheck log files in: {logger.log_dir}")
    print(f"Check performance metrics in: {logger.performance_metrics_file}")


if __name__ == "__main__":
    main()

