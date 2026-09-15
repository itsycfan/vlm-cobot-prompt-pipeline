"""
System logging module for human-robot collaborative assembly framework.

This module provides comprehensive logging capabilities including:
- Runtime logs (general operations)
- Error logs (exceptions and failures)
- Performance metrics (CSV format for time series analysis)
"""

import logging
import os
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional
import csv
from logging.handlers import RotatingFileHandler

# Import config module (circular import handled by lazy loading)
try:
    import importlib
    _config_module = importlib.import_module('infra_config')
    get_config = _config_module.get_config
except ImportError:
    get_config = None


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
        current_file_dir = Path(__file__).parent  # code/ directory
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

