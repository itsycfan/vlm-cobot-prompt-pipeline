"""
Global configuration management module.

Centralizes all system configuration including paths, API keys, and system parameters.
All modules should read configuration from this module instead of hardcoding values.
"""

import json
import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List


class Config:
    """
    Global configuration manager.
    
    Loads configuration from JSON files and provides unified access interface.
    Supports nested key access using dot notation (e.g., "paths.perception.raw_videos").
    Includes parameter version management for Online Adaptation.
    """
    
    def __init__(self, config_dir: Optional[str] = None):
        """
        Initialize configuration manager.
        
        Args:
            config_dir: Directory containing config files. If None, uses default location.
        """
        # Determine config directory
        if config_dir is None:
            current_file_dir = Path(__file__).parent  # code/ directory
            config_dir = str(current_file_dir / "data" / "configs")
        
        self.config_dir = Path(config_dir)
        self._lock = threading.Lock()
        self._logger = None  # Lazy initialization to avoid circular import
        
        # Load configuration files (no lock needed during initialization)
        self.system_config = self._load_json("system.json", {})
        self.hardware_config = self._load_json("hardware.json", {})
        self.parameters_config = self._load_json("parameters.json", {})
        
        # Initialize parameter history
        self._init_parameter_history()
        
        # Ensure all directories exist
        self._ensure_directories()
        
        # Validate configurations (use print instead of logger to avoid circular import)
        try:
            self.validate_config()
        except ValueError as e:
            print(f"Warning: Configuration validation failed: {e}")
    
    def _get_logger(self):
        """Lazy initialization of logger to avoid circular import."""
        if self._logger is None:
            try:
                import importlib
                _log_module = importlib.import_module('infra_log')
                Logger = _log_module.Logger
                self._logger = Logger(__name__)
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
    
    def _load_json(self, filename: str, default: Dict[str, Any]) -> Dict[str, Any]:
        """Load JSON configuration file."""
        filepath = self.config_dir / filename
        if filepath.exists():
            try:
                with open(filepath, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                self._log("warning", f"Failed to load {filename}: {e}. Using defaults.")
                return default
        return default
    
    def _save_json(self, filename: str, config_dict: Dict[str, Any]) -> None:
        """Save configuration dictionary to JSON file."""
        filepath = self.config_dir / filename
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(config_dict, f, indent=2, ensure_ascii=False)
        except Exception as e:
            self._log("error", f"Failed to save {filename}: {e}")
            raise
    
    def _ensure_directories(self) -> None:
        """Ensure all configured directories exist."""
        # Directly access system_config to avoid lock during initialization
        paths = self.system_config.get("paths", {})
        
        def get_all_paths(d: Dict[str, Any]) -> List[str]:
            paths_list = []
            for key, value in d.items():
                if isinstance(value, dict):
                    paths_list.extend(get_all_paths(value))
                elif isinstance(value, str) and ("/" in value or "\\" in value):
                    paths_list.append(value)
            return paths_list
        
        all_paths = get_all_paths(paths)
        
        for path_str in all_paths:
            try:
                if not os.path.isabs(path_str):
                    project_root = Path(__file__).parent.parent
                    full_path = project_root / path_str
                else:
                    full_path = Path(path_str)
                
                if not full_path.suffix:
                    full_path.mkdir(parents=True, exist_ok=True)
                else:
                    full_path.parent.mkdir(parents=True, exist_ok=True)
            except Exception as e:
                self._log("warning", f"Failed to create directory {path_str}: {e}")
    
    def _init_parameter_history(self) -> None:
        """Initialize parameter history storage."""
        try:
            # Directly access system_config to avoid lock during initialization
            paths = self.system_config.get("paths", {})
            optimization = paths.get("optimization", {})
            tuning_path = optimization.get("parameter_tuning")
            
            if tuning_path:
                if not os.path.isabs(tuning_path):
                    project_root = Path(__file__).parent.parent
                    history_dir = project_root / tuning_path
                else:
                    history_dir = Path(tuning_path)
                history_dir.mkdir(parents=True, exist_ok=True)
            else:
                raise ValueError("Path not found")
        except Exception:
            # Fallback: create in default location
            current_file_dir = Path(__file__).parent
            history_dir = current_file_dir / "data" / "Layer5OAO" / "parameter_tuning"
            history_dir.mkdir(parents=True, exist_ok=True)
    
    def _get_history_file(self) -> Path:
        """Get path to parameter history file."""
        try:
            # Directly access system_config to avoid lock issues
            paths = self.system_config.get("paths", {})
            optimization = paths.get("optimization", {})
            tuning_path = optimization.get("parameter_tuning")
            
            if tuning_path:
                if not os.path.isabs(tuning_path):
                    project_root = Path(__file__).parent.parent
                    history_dir = project_root / tuning_path
                else:
                    history_dir = Path(tuning_path)
                return history_dir / "parameter_history.json"
            else:
                raise ValueError("Path not found")
        except Exception:
            current_file_dir = Path(__file__).parent
            history_dir = current_file_dir / "data" / "Layer5OAO" / "parameter_tuning"
            return history_dir / "parameter_history.json"
    
    def _load_history(self) -> List[Dict[str, Any]]:
        """Load parameter adjustment history."""
        history_file = self._get_history_file()
        if history_file.exists():
            try:
                with open(history_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                self._log("warning", f"Failed to load parameter history: {e}")
                return []
        return []
    
    def _save_history(self, history: List[Dict[str, Any]]) -> None:
        """Save parameter adjustment history."""
        history_file = self._get_history_file()
        try:
            with open(history_file, 'w', encoding='utf-8') as f:
                json.dump(history, f, indent=2, ensure_ascii=False)
        except Exception as e:
            self._log("error", f"Failed to save parameter history: {e}")
            raise
    
    def _get_nested(self, config_dict: Dict[str, Any], key: str, default: Any) -> Any:
        """
        Get nested value from dictionary using dot notation.
        
        Args:
            config_dict: Dictionary to search
            key: Dot-notation key (e.g., "paths.perception.raw_videos")
            default: Default value if not found
            
        Returns:
            Value or default
        """
        keys = key.split('.')
        current = config_dict
        
        for k in keys:
            if isinstance(current, dict) and k in current:
                current = current[k]
            else:
                return default
        
        return current
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value using dot notation.
        
        Supports nested key access:
        - "paths.perception.raw_videos" -> system_config["paths"]["perception"]["raw_videos"]
        - "llm.model" -> system_config["llm"]["model"]
        - "decision.critical_threshold" -> parameters_config["decision"]["critical_threshold"]
        
        Args:
            key: Configuration key (supports dot notation for nested access)
            default: Default value if key not found
            
        Returns:
            Configuration value or default
        """
        with self._lock:
            # Try to find in system config first
            value = self._get_nested(self.system_config, key, None)
            if value is not None:
                return value
            
            # Try hardware config
            value = self._get_nested(self.hardware_config, key, None)
            if value is not None:
                return value
            
            # Try parameters config
            value = self._get_nested(self.parameters_config, key, None)
            if value is not None:
                return value
            
            return default
    
    def get_path(self, key: str, default: Optional[str] = None) -> str:
        """
        Get path configuration value and convert to absolute path.
        
        Args:
            key: Path configuration key (e.g., "paths.perception.raw_videos")
            default: Default path if key not found
            
        Returns:
            Absolute path string
        """
        path_str = self.get(key, default)
        if path_str is None:
            raise ValueError(f"Path configuration '{key}' not found and no default provided")
        
        if not os.path.isabs(path_str):
            project_root = Path(__file__).parent.parent
            return str(project_root / path_str)
        
        return path_str
    
    def validate_config(self) -> None:
        """
        Validate configuration files for required fields and value ranges.
        
        Raises:
            ValueError: If validation fails
        """
        errors = []
        
        # Validate system config
        if not self.system_config:
            errors.append("system.json is empty or missing")
        
        # Validate LLM/VLM config
        if not self.system_config.get("llm", {}).get("api_key"):
            errors.append("LLM API key is missing")
        if not self.system_config.get("vlm", {}).get("api_key"):
            errors.append("VLM API key is missing")
        
        # Validate parameters config
        decision_params = self.parameters_config.get("decision", {})
        if decision_params:
            # Validate thresholds (should be 0-1)
            for threshold_key in ["critical_threshold", "major_threshold", "score_threshold"]:
                value = decision_params.get(threshold_key)
                if value is not None and (not isinstance(value, (int, float)) or value < 0 or value > 1):
                    errors.append(f"decision.{threshold_key} must be between 0 and 1, got {value}")
            
            # Validate weights sum to 1
            weights = decision_params.get("weights", {})
            if weights:
                weight_sum = sum(weights.values())
                if abs(weight_sum - 1.0) > 0.01:
                    errors.append(f"decision.weights must sum to 1.0, got {weight_sum}")
        
        execution_params = self.parameters_config.get("execution", {})
        if execution_params:
            # Validate inference runs (should be positive integer)
            runs = execution_params.get("vlm_inference_runs")
            if runs is not None and (not isinstance(runs, int) or runs < 1):
                errors.append(f"execution.vlm_inference_runs must be positive integer, got {runs}")
            
            # Validate thresholds (should be 0-1)
            for threshold_key in ["confidence_threshold", "overlap_threshold"]:
                value = execution_params.get(threshold_key)
                if value is not None and (not isinstance(value, (int, float)) or value < 0 or value > 1):
                    errors.append(f"execution.{threshold_key} must be between 0 and 1, got {value}")
        
        if errors:
            error_msg = "Configuration validation failed:\n" + "\n".join(f"  - {e}" for e in errors)
            print(f"[ERROR] {error_msg}")
            raise ValueError(error_msg)
    
    def update(self, key: str, value: Any, config_type: str = "system") -> None:
        """
        Update configuration value (without version history).
        
        Args:
            key: Configuration key (dot notation)
            value: New value
            config_type: Which config to update ("system", "hardware", "parameters")
        """
        with self._lock:
            keys = key.split('.')
            
            if config_type == "system":
                config_dict = self.system_config
                filename = "system.json"
            elif config_type == "hardware":
                config_dict = self.hardware_config
                filename = "hardware.json"
            elif config_type == "parameters":
                config_dict = self.parameters_config
                filename = "parameters.json"
            else:
                raise ValueError(f"Unknown config type: {config_type}")
            
            # Get old value
            old_value = self._get_nested(config_dict, key, None)
            
            # Navigate to the parent of the target key
            current = config_dict
            for k in keys[:-1]:
                if k not in current:
                    current[k] = {}
                current = current[k]
            
            # Set the value
            current[keys[-1]] = value
            
            # Save to file
            self._save_json(filename, config_dict)
            
            self._log("info", f"Updated {config_type} config: {key} = {value} (was {old_value})")
    
    def update_with_history(
        self,
        key: str,
        value: Any,
        reason: str,
        module: str = "unknown",
        config_type: str = "parameters"
    ) -> int:
        """
        Update parameter with version history tracking.
        
        Args:
            key: Parameter key (dot notation, e.g., "decision.critical_threshold")
            value: New parameter value
            reason: Reason for adjustment
            module: Module name (e.g., "decision", "execution")
            config_type: Which config to update (default: "parameters")
            
        Returns:
            Version ID of this adjustment
        """
        with self._lock:
            # Get old value
            if config_type == "parameters":
                old_value = self._get_nested(self.parameters_config, key, None)
            elif config_type == "system":
                old_value = self._get_nested(self.system_config, key, None)
            elif config_type == "hardware":
                old_value = self._get_nested(self.hardware_config, key, None)
            else:
                raise ValueError(f"Unknown config type: {config_type}")
            
            # Update the parameter (call update without lock since we already hold it)
            keys = key.split('.')
            if config_type == "system":
                config_dict = self.system_config
                filename = "system.json"
            elif config_type == "hardware":
                config_dict = self.hardware_config
                filename = "hardware.json"
            elif config_type == "parameters":
                config_dict = self.parameters_config
                filename = "parameters.json"
            else:
                raise ValueError(f"Unknown config type: {config_type}")
            
            # Navigate to the parent of the target key
            current = config_dict
            for k in keys[:-1]:
                if k not in current:
                    current[k] = {}
                current = current[k]
            
            # Set the value
            current[keys[-1]] = value
            
            # Save to file
            self._save_json(filename, config_dict)
            
            # Record in history
            history = self._load_history()
            version_id = len(history) + 1
            
            history_entry = {
                "version_id": version_id,
                "timestamp": datetime.now().isoformat(),
                "parameter_name": key,
                "old_value": old_value,
                "new_value": value,
                "reason": reason,
                "module": module,
                "config_type": config_type
            }
            
            history.append(history_entry)
            self._save_history(history)
            
            # Log the adjustment
            logger = self._get_logger()
            if logger:
                logger.log_parameter_adjustment(key, old_value, value, reason, module)
            
            self._log("info", f"Parameter updated with history: {key} = {value} (version {version_id})")
            
            return version_id
    
    def get_parameter_history(
        self,
        parameter_name: Optional[str] = None,
        module: Optional[str] = None,
        limit: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Get parameter adjustment history.
        
        Args:
            parameter_name: Filter by parameter name (None for all)
            module: Filter by module name (None for all)
            limit: Maximum number of entries to return (None for all)
            
        Returns:
            List of history entries, sorted by version_id (newest first)
        """
        with self._lock:
            history = self._load_history()
            
            # Filter by parameter name if specified
            if parameter_name:
                history = [h for h in history if h.get("parameter_name") == parameter_name]
            
            # Filter by module if specified
            if module:
                history = [h for h in history if h.get("module") == module]
            
            # Sort by version_id (newest first)
            history.sort(key=lambda x: x.get("version_id", 0), reverse=True)
            
            # Apply limit
            if limit:
                history = history[:limit]
            
            return history
    
    def rollback_parameter(self, version_id: int) -> bool:
        """
        Rollback parameter to a specific version.
        
        Args:
            version_id: Version ID to rollback to
            
        Returns:
            True if rollback successful, False otherwise
        """
        with self._lock:
            history = self._load_history()
            
            # Find the target version
            target_entry = None
            for entry in history:
                if entry.get("version_id") == version_id:
                    target_entry = entry
                    break
            
            if not target_entry:
                self._log("error", f"Version {version_id} not found in history")
                return False
            
            # Get the parameter value from the target version
            parameter_name = target_entry["parameter_name"]
            target_value = target_entry["new_value"]
            config_type = target_entry.get("config_type", "parameters")
            
            # Rollback by updating the parameter
            keys = parameter_name.split('.')
            if config_type == "parameters":
                config_dict = self.parameters_config
                filename = "parameters.json"
            elif config_type == "system":
                config_dict = self.system_config
                filename = "system.json"
            elif config_type == "hardware":
                config_dict = self.hardware_config
                filename = "hardware.json"
            else:
                self._log("error", f"Unknown config type: {config_type}")
                return False
            
            # Navigate to the parent of the target key
            current = config_dict
            for k in keys[:-1]:
                if k not in current:
                    current[k] = {}
                current = current[k]
            
            # Set the value
            current[keys[-1]] = target_value
            
            # Save to file
            self._save_json(filename, config_dict)
            
            # Record rollback in history
            reason = f"Rollback to version {version_id}"
            history = self._load_history()
            version_id_new = len(history) + 1
            
            history_entry = {
                "version_id": version_id_new,
                "timestamp": datetime.now().isoformat(),
                "parameter_name": parameter_name,
                "old_value": self._get_nested(config_dict, parameter_name, None),
                "new_value": target_value,
                "reason": reason,
                "module": "system",
                "config_type": config_type
            }
            
            history.append(history_entry)
            self._save_history(history)
            
            self._log("info", f"Rolled back {parameter_name} to version {version_id} (value: {target_value})")
            return True
    
    def reload(self) -> None:
        """Reload all configuration files."""
        with self._lock:
            self.system_config = self._load_json("system.json", {})
            self.hardware_config = self._load_json("hardware.json", {})
            self.parameters_config = self._load_json("parameters.json", {})
            try:
                self.validate_config()
            except ValueError:
                pass  # Just warn, don't fail
            self._log("info", "Configuration reloaded")


# Global config instance (singleton pattern)
_global_config: Optional[Config] = None
_config_lock = threading.Lock()


def get_config(config_dir: Optional[str] = None) -> Config:
    """
    Get global configuration instance (singleton).
    
    Args:
        config_dir: Optional config directory. Only used on first call.
        
    Returns:
        Global Config instance
    """
    global _global_config
    with _config_lock:
        if _global_config is None:
            _global_config = Config(config_dir)
        return _global_config


def main():
    """
    Test function for Config module.
    Demonstrates configuration access and path resolution.
    """
    print("=" * 60)
    print("Testing Config Module")
    print("=" * 60)
    
    # Initialize config
    config = get_config()
    print(f"\n✓ Config initialized")
    print(f"  Config directory: {config.config_dir}")
    
    # Test path access
    print("\n1. Testing path access...")
    test_paths = [
        "paths.perception.raw_videos",
        "paths.decision.task_specs",
        "paths.execution.localization_results",
        "paths.logs.base",
        "paths.configs.base"
    ]
    
    for path_key in test_paths:
        try:
            path_value = config.get_path(path_key)
            print(f"  ✓ {path_key}: {path_value}")
        except Exception as e:
            print(f"  ✗ {path_key}: {e}")
    
    # Test nested config access
    print("\n2. Testing nested configuration access...")
    test_configs = [
        "system.mode",
        "llm.model",
        "vlm.model",
        "logging.log_level",
        "online_adaptation.task_threshold"
    ]
    
    for config_key in test_configs:
        value = config.get(config_key)
        print(f"  ✓ {config_key}: {value}")
    
    # Test parameter update with history
    print("\n3. Testing parameter update with history...")
    try:
        old_value = config.get("decision.critical_threshold")
        version_id = config.update_with_history(
            "decision.critical_threshold",
            0.85,
            "Test adjustment for validation",
            "test"
        )
        print(f"  ✓ Updated decision.critical_threshold to 0.85 (version {version_id})")
        
        # Restore original value
        config.update_with_history(
            "decision.critical_threshold",
            old_value,
            "Restore original value",
            "test"
        )
        print(f"  ✓ Restored original value")
    except Exception as e:
        print(f"  ✗ Failed: {e}")
    
    # Test parameter history
    print("\n4. Testing parameter history...")
    try:
        history = config.get_parameter_history(limit=5)
        print(f"  ✓ Retrieved {len(history)} history entries")
        if history:
            latest = history[0]
            print(f"    Latest: {latest.get('parameter_name')} = {latest.get('new_value')} (v{latest.get('version_id')})")
    except Exception as e:
        print(f"  ✗ Failed: {e}")
    
    print("\n" + "=" * 60)
    print("All tests completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
