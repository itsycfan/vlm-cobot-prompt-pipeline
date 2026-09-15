"""Global configuration management with embedded configs and dot-notation access."""

import copy
import os
import threading
from pathlib import Path
from typing import Dict, Any, Optional, List


DEFAULT_SYSTEM_CONFIG: Dict[str, Any] = {
    "system": {
        "mode": "online_real",
        "description": "System mode: 'offline_test' or 'online_real'",
    },
    "paths": {
        "base_data_dir": "code/data",
        "multimodal_perception": {
            "base": "code/data/Layer1MMP",
            "raw_videos": "code/data/Layer1MMP/raw_videos",
            "reference_videos": "code/data/Layer1MMP/reference_videos",
            "extracted_frames": "code/data/Layer1MMP/extracted_frames",
        },
        "semantic_diagnosis": {
            "base": "code/data/Layer2STD",
            "task_specs": "code/data/Layer2STD/task_specs",
            "prompts": "code/data/Layer2STD/prompts",
            "diagnosis_results": "code/data/Layer2STD/diagnosis_results",
        },
        "spatial_vision": {
            "base": "code/data/Layer3SVA",
            "localization_results": "code/data/Layer3SVA/localization_results",
            "calibration_models": "code/data/Layer3SVA/calibration_models",
            "prompts": "code/data/Layer3SVA/prompts",
            "execution_logs": "code/data/Layer3SVA/execution_logs",
        },
        "collaborative_guidance": {
            "base": "code/data/Layer4CGC",
            "path_planning_logs": "code/data/Layer4CGC/path_planning_logs",
            "robot_control_logs": "code/data/Layer4CGC/robot_control_logs",
        },
        "online_optimization": {
            "base": "code/data/Layer5OAO",
            "feedback_alignment": "code/data/Layer5OAO/feedback_alignment",
            "parameter_tuning": "code/data/Layer5OAO/parameter_tuning",
            "online_adaptation_log": "code/data/Layer5OAO/online_adaptation_log",
        },
        "_deprecated_aliases": {
            "perception": "multimodal_perception",
            "decision": "semantic_diagnosis",
            "execution": "spatial_vision",
            "optimization": "online_optimization",
        },
        "logs": {
            "base": "code/data/00_logs",
            "runtime_log": "code/data/00_logs",
            "error_log": "code/data/00_logs",
            "performance_metrics": "code/data/00_logs",
        },
        "configs": {
            "base": "code/data/00_configs",
            "system_config": "code/data/00_configs/system.json",
            "hardware_config": "code/data/00_configs/hardware.json",
            "parameters_config": "code/data/00_configs/parameters.json",
        },
        "test": {
            "base": "code/data/00_test",
            "videos": "code/data/00_test/videos",
            "images": "code/data/00_test/images",
        },
    },
    "llm": {
        "model": "gpt-4o",
        "api_key": "YOUR_API_KEY_HERE",
        "base_url": "https://api.openai.com/v1",
        "temperature": 0.7,
        "max_tokens": 2000,
        "timeout": 30,
        "max_retries": 3,
    },
    "vlm": {
        "model": "claude-sonnet-4-5-20250929",
        "api_key": "YOUR_API_KEY_HERE",
        "base_url": "https://api.anthropic.com/v1",
        "temperature": 0.7,
        "max_tokens": 1000,
        "timeout": 30,
        "max_retries": 3,
    },
    "logging": {
        "log_dir": "code/data/00_logs",
        "log_level": "INFO",
        "max_bytes": 10485760,
        "backup_count": 5,
        "performance_metrics_file": "code/data/00_logs/performance_metrics.csv",
    },
    "diagnosis": {
        "mode": "observation",
        "description": "Diagnosis mode: 'observation' (only diagnose, no intervention) or 'intervention' (force intervention on FAIL)",
        "force_intervention": False,
    },
    "online_adaptation": {
        "enabled": False,
        "task_threshold": 15,
        "description": "Trigger parameter adjustment after N tasks (default: 15-20)",
        "ab_test_runs": 10,
        "improvement_threshold": 0.05,
        "description_improvement": "Minimum improvement percentage (5%) to consider parameter adjustment successful",
    },
    "timeout": {
        "default": 30,
        "llm_call": 30,
        "vlm_call": 30,
        "robot_operation": 60,
        "vision_processing": 10,
    },
    "retry": {
        "default_max_retries": 3,
        "llm_max_retries": 3,
        "vlm_max_retries": 3,
        "robot_max_retries": 2,
        "retry_delay": 1.0,
    },
}


DEFAULT_HARDWARE_CONFIG: Dict[str, Any] = {
    "robot": {
        "type": "UR10",
        "ip_address": "10.10.220.251",
        "port": 30003,
        "workspace": {
            "x_min": -0.5,
            "x_max": 0.5,
            "y_min": -0.5,
            "y_max": 0.5,
            "z_min": 0.0,
            "z_max": 0.8,
        },
        "safety_limits": {
            "max_velocity": 0.5,
            "max_acceleration": 0.3,
            "emergency_stop_enabled": True,
        },
        "joint_limits": {
            "joint_4": {
                "min": -90,
                "max": 90,
                "description": "Wrist 1 rotation (degrees)",
            },
            "joint_5": {
                "min": -90,
                "max": 90,
                "description": "Wrist 2 pitch (degrees)",
            },
            "joint_6": {
                "min": -45,
                "max": 45,
                "description": "Wrist 3 rotation (degrees) - strict limit for wrist guidance",
            },
        },
        "wrist_guidance": {
            "enabled": True,
            "max_roll_deg": 30,
            "max_pitch_deg": 30,
            "max_yaw_deg": 45,
            "preferred_pitch_deg": -15,
            "max_orientation_change_rate_deg_per_waypoint": 5,
            "description": "Constraints based on human ergonomics (ISO/TS 15066) and wrist natural range of motion",
        },
    },
    "end_effector_camera": {
        "resolution": {"width": 1920, "height": 1080},
        "fps": 30,
        "camera_matrix": {
            "fx": 1000.0,
            "fy": 1000.0,
            "cx": 960.0,
            "cy": 540.0,
        },
        "distortion_coefficients": {
            "k1": 0.0,
            "k2": 0.0,
            "p1": 0.0,
            "p2": 0.0,
            "k3": 0.0,
        },
    },
    "workstation_cameras": {
        "camera_robot": {
            "type": "mobile",
            "description": "Mobile camera on robot end effector",
            "resolution": {"width": 1920, "height": 1080},
            "fps": 30,
            "calibration_file": "code/data/execution/calibration_models/camera_robot.json",
        },
        "camera_infront_right": {
            "type": "fixed",
            "description": "Fixed camera in front right position",
            "resolution": {"width": 1920, "height": 1080},
            "fps": 30,
            "calibration_file": "code/data/execution/calibration_models/camera_infront_right.json",
        },
        "camera_infront_left": {
            "type": "fixed",
            "description": "Fixed camera in front left position",
            "resolution": {"width": 1920, "height": 1080},
            "fps": 30,
            "calibration_file": "code/data/execution/calibration_models/camera_infront_left.json",
        },
        "camera_top_right": {
            "type": "fixed",
            "description": "Fixed camera at top right position",
            "resolution": {"width": 1920, "height": 1080},
            "fps": 30,
            "calibration_file": "code/data/execution/calibration_models/camera_top_right.json",
        },
        "camera_top_left": {
            "type": "fixed",
            "description": "Fixed camera at top left position",
            "resolution": {"width": 1920, "height": 1080},
            "fps": 30,
            "calibration_file": "code/data/execution/calibration_models/camera_top_left.json",
        },
    },
    "magnetic_guidance": {
        "magnetic_force": 0.5,
        "response_delay_ms": 50,
        "safety_cutoff_force": 2.0,
        "enabled": True,
    },
}


DEFAULT_PARAMETERS_CONFIG: Dict[str, Any] = {
    "decision": {
        "critical_threshold": 0.8,
        "major_threshold": 0.6,
        "score_threshold": 0.75,
        "weights": {
            "w_safety": 0.4,
            "w_spatial": 0.3,
            "w_operation": 0.3,
        },
    },
    "execution": {
        "vlm_inference_runs": 3,
        "confidence_threshold": 0.7,
        "overlap_threshold": 0.8,
    },
    "perception": {
        "mediapipe": {
            "min_detection_confidence": 0.5,
            "min_tracking_confidence": 0.5,
        },
    },
    "vision": {
        "canny": {
            "low_threshold": 30,
            "high_threshold": 100,
            "auto_threshold": True,
        },
        "hough_circles": {
            "dp": 1,
            "min_dist": 50,
            "param1": 50,
            "param2": 30,
            "min_radius": None,
            "max_radius": None,
        },
        "min_area_ratio": 0.03,
        "max_area_ratio": 0.60,
        "min_aspect_ratio": 0.6,
        "max_aspect_ratio": 1.5,
        "ideal_size_ratio": 0.25,
    },
}


class Config:
    """Global configuration manager with embedded configs and dot-notation access."""

    def __init__(self, config_dir: Optional[str] = None):
        self._lock = threading.Lock()
        self._logger = None  # Lazy init to avoid circular import
        self.system_config = copy.deepcopy(DEFAULT_SYSTEM_CONFIG)
        self.hardware_config = copy.deepcopy(DEFAULT_HARDWARE_CONFIG)
        self.parameters_config = copy.deepcopy(DEFAULT_PARAMETERS_CONFIG)
        self._ensure_directories()
        try:
            self.validate_config()
        except ValueError as e:
            print(f"Warning: Configuration validation failed: {e}")
    
    def _get_logger(self):
        """Lazy initialization of logger to avoid circular import."""
        if self._logger is None:
            try:
                import importlib
                import sys
                current_dir = os.path.dirname(os.path.abspath(__file__))
                if current_dir not in sys.path:
                    sys.path.insert(0, current_dir)
                _log_module = importlib.import_module('infra_log')
                self._logger = _log_module.Logger(__name__)
            except ImportError:
                self._logger = None
        return self._logger
    
    def _log(self, level: str, message: str):
        """Log message using logger if available, otherwise use print."""
        logger = self._get_logger()
        if logger:
            getattr(logger, level.lower())(message)
        else:
            print(f"[{level}] {message}")
    
    def _ensure_directories(self) -> None:
        """Ensure all configured directories exist."""
        def get_all_paths(d: Dict[str, Any]) -> List[str]:
            paths_list = []
            for value in d.values():
                if isinstance(value, dict):
                    paths_list.extend(get_all_paths(value))
                elif isinstance(value, str) and ("/" in value or "\\" in value):
                    paths_list.append(value)
            return paths_list
        
        all_paths = get_all_paths(self.system_config.get("paths", {}))
        for path_str in all_paths:
            try:
                if not os.path.isabs(path_str):
                    full_path = Path(__file__).parent.parent.parent / path_str
                else:
                    full_path = Path(path_str)
                (full_path if not full_path.suffix else full_path.parent).mkdir(parents=True, exist_ok=True)
            except Exception as e:
                self._log("warning", f"Failed to create directory {path_str}: {e}")
    def _get_nested(self, config_dict: Dict[str, Any], key: str, default: Any) -> Any:
        """Get nested value from dictionary using dot notation."""
        current = config_dict
        for k in key.split('.'):
            if isinstance(current, dict) and k in current:
                current = current[k]
            else:
                return default
        return current
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value using dot notation (searches system, hardware, parameters configs)."""
        with self._lock:
            for config_dict in [self.system_config, self.hardware_config, self.parameters_config]:
                value = self._get_nested(config_dict, key, None)
                if value is not None:
                    return value
            return default
    
    def get_path(self, key: str, default: Optional[str] = None) -> str:
        """Get path configuration value and convert to absolute path."""
        path_str = self.get(key, default)
        if path_str is None:
            raise ValueError(f"Path configuration '{key}' not found and no default provided")
        if not os.path.isabs(path_str):
            return str(Path(__file__).parent.parent.parent / path_str)
        return path_str
    
    def validate_config(self) -> None:
        """Validate configuration for required fields and value ranges."""
        errors = []
        if not self.system_config:
            errors.append("system configuration is empty or missing")
        if not self.system_config.get("llm", {}).get("api_key"):
            errors.append("LLM API key is missing")
        if not self.system_config.get("vlm", {}).get("api_key"):
            errors.append("VLM API key is missing")
        
        decision_params = self.parameters_config.get("decision", {})
        if decision_params:
            for threshold_key in ["critical_threshold", "major_threshold", "score_threshold"]:
                value = decision_params.get(threshold_key)
                if value is not None and (not isinstance(value, (int, float)) or value < 0 or value > 1):
                    errors.append(f"decision.{threshold_key} must be between 0 and 1, got {value}")
            weights = decision_params.get("weights", {})
            if weights and abs(sum(weights.values()) - 1.0) > 0.01:
                errors.append(f"decision.weights must sum to 1.0, got {sum(weights.values())}")
        
        execution_params = self.parameters_config.get("execution", {})
        if execution_params:
            runs = execution_params.get("vlm_inference_runs")
            if runs is not None and (not isinstance(runs, int) or runs < 1):
                errors.append(f"execution.vlm_inference_runs must be positive integer, got {runs}")
            for threshold_key in ["confidence_threshold", "overlap_threshold"]:
                value = execution_params.get(threshold_key)
                if value is not None and (not isinstance(value, (int, float)) or value < 0 or value > 1):
                    errors.append(f"execution.{threshold_key} must be between 0 and 1, got {value}")
        
        if errors:
            error_msg = "Configuration validation failed:\n" + "\n".join(f"  - {e}" for e in errors)
            print(f"[ERROR] {error_msg}")
            raise ValueError(error_msg)
    
    def update(self, key: str, value: Any, config_type: str = "system") -> None:
        """Update configuration value in memory."""
        with self._lock:
            config_map = {"system": self.system_config, "hardware": self.hardware_config, "parameters": self.parameters_config}
            if config_type not in config_map:
                raise ValueError(f"Unknown config type: {config_type}")
            config_dict = config_map[config_type]
            old_value = self._get_nested(config_dict, key, None)
            keys = key.split(".")
            current = config_dict
            for k in keys[:-1]:
                if k not in current or not isinstance(current[k], dict):
                    current[k] = {}
                current = current[k]
            current[keys[-1]] = value
            self._log("info", f"Updated {config_type} config: {key} = {value} (was {old_value})")
    
    def update_with_history(self, key: str, value: Any, reason: str, module: str = "unknown", config_type: str = "parameters") -> int:
        """Backward-compatible wrapper: calls update and returns dummy version ID."""
        self.update(key, value, config_type=config_type)
        return 1

    def get_parameter_history(self, parameter_name: Optional[str] = None, module: Optional[str] = None, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """Backward-compatible stub: returns empty list since history is not persisted."""
        return []

    def rollback_parameter(self, version_id: int) -> bool:
        """Backward-compatible stub: returns False since history is not persisted."""
        self._log("warning", f"rollback_parameter({version_id}) called but history tracking is disabled")
        return False
    
    def reload(self) -> None:
        """Reload configuration from embedded defaults, resetting any in-memory changes."""
        with self._lock:
            self.system_config = copy.deepcopy(DEFAULT_SYSTEM_CONFIG)
            self.hardware_config = copy.deepcopy(DEFAULT_HARDWARE_CONFIG)
            self.parameters_config = copy.deepcopy(DEFAULT_PARAMETERS_CONFIG)
            try:
                self.validate_config()
            except ValueError:
                pass
            self._log("info", "Configuration reloaded from embedded defaults")


_global_config: Optional[Config] = None
_config_lock = threading.Lock()


def get_config(config_dir: Optional[str] = None) -> Config:
    """Get global configuration instance (singleton)."""
    global _global_config
    with _config_lock:
        if _global_config is None:
            _global_config = Config(config_dir)
        return _global_config


def main():
    """Test function for Config module."""
    print("=" * 60)
    print("Testing Config Module")
    print("=" * 60)
    config = get_config()
    print(f"\n✓ Config initialized")
    
    print("\n1. Testing path access...")
    test_paths = ["paths.perception.raw_videos", "paths.decision.task_specs", "paths.execution.localization_results", "paths.logs.base", "paths.configs.base"]
    for path_key in test_paths:
        try:
            print(f"  ✓ {path_key}: {config.get_path(path_key)}")
        except Exception as e:
            print(f"  ✗ {path_key}: {e}")
    
    print("\n2. Testing nested configuration access...")
    test_configs = ["system.mode", "llm.model", "vlm.model", "logging.log_level", "online_adaptation.task_threshold"]
    for config_key in test_configs:
        print(f"  ✓ {config_key}: {config.get(config_key)}")
    
    print("\n3. Testing parameter update with history...")
    try:
        old_value = config.get("decision.critical_threshold")
        version_id = config.update_with_history("decision.critical_threshold", 0.85, "Test adjustment", "test")
        print(f"  ✓ Updated decision.critical_threshold to 0.85 (version {version_id})")
        config.update_with_history("decision.critical_threshold", old_value, "Restore", "test")
        print(f"  ✓ Restored original value")
    except Exception as e:
        print(f"  ✗ Failed: {e}")
    
    print("\n4. Testing parameter history...")
    try:
        history = config.get_parameter_history(limit=5)
        print(f"  ✓ Retrieved {len(history)} history entries")
    except Exception as e:
        print(f"  ✗ Failed: {e}")
    
    print("\n" + "=" * 60)
    print("All tests completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
