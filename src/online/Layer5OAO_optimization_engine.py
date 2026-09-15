"""
Layer 5 OAO - Optimization Engine

Main orchestration module for Online Adaptation Optimization.
Monitors expert annotation files and triggers LLM-based optimization analysis
when threshold is reached (default: every 10 files).
"""

import json
import os
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional
import glob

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
    _llm_module = importlib.import_module('infra_llm_client')
    get_llm_client = _llm_module.get_llm_client
except ImportError:
    get_llm_client = None

try:
    import importlib
    _prompt_module = importlib.import_module('Layer5OAO_optimization_prompt')
    OptimizationPrompt = _prompt_module.OptimizationPrompt
except ImportError:
    OptimizationPrompt = None


class OptimizationEngine:
    """
    Main optimization engine for Layer5OAO.
    
    Monitors expert annotation files and triggers optimization analysis
    when the threshold is reached.
    """
    
    def __init__(self, config=None):
        """
        Initialize optimization engine.
        
        Args:
            config: Config instance. If None, uses global config.
        """
        if config is None and get_config:
            try:
                config = get_config()
            except Exception:
                config = None
        
        self.config = config
        
        # Initialize logger
        self.logger = None
        if Logger:
            try:
                self.logger = Logger(__name__)
            except Exception:
                self.logger = None
        
        # Determine base directory
        current_dir = Path(__file__).parent
        self.base_dir = current_dir / "data" / "Layer5OAO"
        
        # Ensure directories exist
        self.feedback_dir = self.base_dir / "feedback_collection"
        self.log_dir = self.base_dir / "system_log_collection"
        self.reports_dir = self.base_dir / "LLM_suggestion_reports"
        self.parameters_file = self.base_dir / "optimization_parameters.json"
        
        for dir_path in [self.feedback_dir, self.log_dir, self.reports_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        # Load optimization parameters
        self.optimization_params = self._load_optimization_parameters()
        
        # Get threshold from parameters
        self.optimization_threshold = self.optimization_params.get(
            "optimization_metadata", {}
        ).get("optimization_cycle_threshold", 10)
    
    def _load_optimization_parameters(self) -> Dict[str, Any]:
        """Load optimization parameters from JSON file."""
        if self.parameters_file.exists():
            try:
                with open(self.parameters_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception as e:
                if self.logger:
                    self.logger.error(f"Failed to load optimization parameters: {e}")
                return {}
        return {}
    
    def count_annotation_files(self) -> int:
        """
        Count expert annotation files in feedback_collection directory.
        
        Returns:
            Number of annotation files (excluding template and sample files)
        """
        if not self.feedback_dir.exists():
            return 0
        
        # Count JSON files, excluding template and sample
        files = list(self.feedback_dir.glob("*.json"))
        count = 0
        for f in files:
            if "template" not in f.name.lower() and "sample" not in f.name.lower():
                count += 1
        
        return count
    
    def load_expert_annotations(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Load expert annotation files.
        
        Args:
            limit: Maximum number of files to load. If None, loads all.
            
        Returns:
            List of annotation dictionaries
        """
        if not self.feedback_dir.exists():
            return []
        
        annotations = []
        files = sorted(self.feedback_dir.glob("*.json"))
        
        for f in files:
            if "template" in f.name.lower() or "sample" in f.name.lower():
                continue
            
            try:
                with open(f, 'r', encoding='utf-8') as file:
                    data = json.load(file)
                    annotations.append(data)
                    
                    if limit and len(annotations) >= limit:
                        break
            except Exception as e:
                if self.logger:
                    self.logger.warning(f"Failed to load annotation file {f}: {e}")
                continue
        
        return annotations
    
    def load_system_logs(self, task_ids: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """
        Load system log files corresponding to expert annotations.
        
        Args:
            task_ids: List of task IDs to match. If None, loads all logs.
            
        Returns:
            List of system log dictionaries
        """
        if not self.log_dir.exists():
            return []
        
        logs = []
        files = sorted(self.log_dir.glob("*.json"))
        
        for f in files:
            try:
                with open(f, 'r', encoding='utf-8') as file:
                    data = json.load(file)
                    
                    # If task_ids specified, only load matching logs
                    if task_ids:
                        task_id = data.get("task_id", "")
                        if task_id not in task_ids:
                            continue
                    
                    logs.append(data)
            except Exception as e:
                if self.logger:
                    self.logger.warning(f"Failed to load log file {f}: {e}")
                continue
        
        return logs
    
    def match_annotations_with_logs(
        self,
        annotations: List[Dict[str, Any]],
        logs: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """
        Match expert annotations with corresponding system logs by task_id.
        
        Args:
            annotations: List of annotation dictionaries
            logs: List of system log dictionaries
            
        Returns:
            List of matched pairs (annotation + log)
        """
        # Create log lookup by task_id
        log_lookup = {log.get("task_id"): log for log in logs}
        
        matched = []
        for ann in annotations:
            task_id = ann.get("task_id", "")
            log = log_lookup.get(task_id, {})
            matched.append({
                "annotation": ann,
                "log": log
            })
        
        return matched
    
    def run_optimization_analysis(self) -> Optional[Dict[str, Any]]:
        """
        Run one optimization analysis cycle.
        
        Returns:
            LLM analysis result dictionary, or None if failed
        """
        if self.logger:
            self.logger.info("Starting optimization analysis cycle")
        
        # Load data
        annotations = self.load_expert_annotations()
        if not annotations:
            if self.logger:
                self.logger.warning("No expert annotations found, skipping analysis")
            return None
        
        # Extract task IDs for log matching
        task_ids = [ann.get("task_id") for ann in annotations if ann.get("task_id")]
        logs = self.load_system_logs(task_ids)
        
        # Match annotations with logs
        matched_data = self.match_annotations_with_logs(annotations, logs)
        
        # Prepare data for prompt
        annotation_list = [m["annotation"] for m in matched_data]
        log_list = [m["log"] for m in matched_data]
        
        # Build prompt
        if not OptimizationPrompt:
            if self.logger:
                self.logger.error("OptimizationPrompt module not available")
            return None
        
        prompt_manager = OptimizationPrompt()
        prompt = prompt_manager.build_prompt(
            expert_annotations=annotation_list,
            system_logs=log_list,
            current_parameters=self.optimization_params,
            optimization_metadata={
                "total_optimization_cycles": self.optimization_params.get(
                    "optimization_metadata", {}
                ).get("total_optimization_cycles", 0),
                "sample_size": len(annotations)
            }
        )
        
        # Call LLM
        if not get_llm_client:
            if self.logger:
                self.logger.error("LLM client not available")
            return None
        
        try:
            llm_client = get_llm_client()
            if self.logger:
                self.logger.info("Calling LLM for optimization analysis...")
            
            # Use JSON mode for structured output
            response = llm_client.call_json(
                prompt=prompt,
                system_prompt="You are an expert system optimization analyst. Analyze the provided data and return optimization recommendations in the exact JSON format specified."
            )
            
            if self.logger:
                self.logger.info("LLM analysis completed successfully")
            
            return response
            
        except Exception as e:
            if self.logger:
                self.logger.error(f"LLM analysis failed: {e}")
            return None
    
    def save_optimization_report(self, analysis_result: Dict[str, Any]) -> str:
        """
        Save LLM optimization analysis report to file.
        
        Args:
            analysis_result: LLM analysis result dictionary
            
        Returns:
            Path to saved report file
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_filename = f"optimization_report_{timestamp}.json"
        report_path = self.reports_dir / report_filename
        
        try:
            with open(report_path, 'w', encoding='utf-8') as f:
                json.dump(analysis_result, f, indent=2, ensure_ascii=False)
            
            if self.logger:
                self.logger.info(f"Saved optimization report to: {report_path}")
            
            return str(report_path)
            
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to save optimization report: {e}")
            return ""
    
    def update_optimization_metadata(self):
        """Update optimization cycle metadata in parameters file."""
        if not self.optimization_params:
            return
        
        metadata = self.optimization_params.get("optimization_metadata", {})
        metadata["last_optimization_timestamp"] = datetime.now().isoformat()
        metadata["total_optimization_cycles"] = metadata.get("total_optimization_cycles", 0) + 1
        self.optimization_params["optimization_metadata"] = metadata
        
        try:
            with open(self.parameters_file, 'w', encoding='utf-8') as f:
                json.dump(self.optimization_params, f, indent=2, ensure_ascii=False)
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to update optimization metadata: {e}")
    
    def check_and_run_optimization(self) -> bool:
        """
        Check if optimization threshold is reached and run analysis if so.
        
        Returns:
            True if optimization was triggered, False otherwise
        """
        file_count = self.count_annotation_files()
        
        if self.logger:
            self.logger.info(f"Current annotation file count: {file_count}, threshold: {self.optimization_threshold}")
        
        # Check if threshold is reached (multiple of threshold)
        if file_count > 0 and file_count % self.optimization_threshold == 0:
            if self.logger:
                self.logger.info(f"Optimization threshold reached ({file_count} files). Running analysis...")
            
            # Run optimization analysis
            result = self.run_optimization_analysis()
            
            if result:
                # Save report
                report_path = self.save_optimization_report(result)
                
                # Update metadata
                self.update_optimization_metadata()
                
                if self.logger:
                    self.logger.info(f"Optimization cycle completed. Report saved to: {report_path}")
                
                return True
            else:
                if self.logger:
                    self.logger.warning("Optimization analysis returned no result")
                return False
        
        return False
    
    def run_continuous_monitoring(self, check_interval_seconds: int = 60):
        """
        Run continuous monitoring loop (for background service).
        
        Args:
            check_interval_seconds: Time between checks in seconds
        """
        import time
        
        if self.logger:
            self.logger.info(f"Starting continuous monitoring (check interval: {check_interval_seconds}s)")
        
        try:
            while True:
                self.check_and_run_optimization()
                time.sleep(check_interval_seconds)
        except KeyboardInterrupt:
            if self.logger:
                self.logger.info("Monitoring stopped by user")
        except Exception as e:
            if self.logger:
                self.logger.error(f"Monitoring error: {e}")


def main():
    """Main entry point for optimization engine."""
    print("=" * 60)
    print("Layer5OAO Optimization Engine")
    print("=" * 60)
    
    engine = OptimizationEngine()
    
    print(f"\n✓ Optimization engine initialized")
    print(f"  Feedback directory: {engine.feedback_dir}")
    print(f"  Log directory: {engine.log_dir}")
    print(f"  Reports directory: {engine.reports_dir}")
    print(f"  Optimization threshold: {engine.optimization_threshold} files")
    
    # Check current status
    file_count = engine.count_annotation_files()
    print(f"\nCurrent annotation file count: {file_count}")
    
    # Check if optimization should run
    if file_count >= engine.optimization_threshold:
        print(f"\nThreshold reached! Running optimization analysis...")
        triggered = engine.check_and_run_optimization()
        
        if triggered:
            print("✓ Optimization analysis completed successfully")
        else:
            print("✗ Optimization analysis failed or returned no result")
    else:
        files_needed = engine.optimization_threshold - (file_count % engine.optimization_threshold)
        print(f"\nThreshold not reached. Need {files_needed} more annotation file(s) to trigger optimization.")
        print("\nTo manually trigger optimization, run:")
        print("  engine.check_and_run_optimization()")
    
    print("\n" + "=" * 60)
    print("Engine ready. Use check_and_run_optimization() to trigger analysis.")
    print("=" * 60)


if __name__ == "__main__":
    main()


