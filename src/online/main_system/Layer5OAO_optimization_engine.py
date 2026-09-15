"""Layer 5 OAO Optimization Engine: Monitors expert annotation files and triggers LLM-based optimization analysis when threshold is reached."""

import json
import re
import sys
import time
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any, Optional

sys.path.insert(0, str(Path(__file__).parent))

try:
    import importlib
    get_config = importlib.import_module('infra_config').get_config
except ImportError:
    get_config = None

try:
    import importlib
    Logger = importlib.import_module('infra_log').Logger
except ImportError:
    Logger = None

try:
    import importlib
    get_llm_client = importlib.import_module('infra_llm_client').get_llm_client
except ImportError:
    get_llm_client = None

try:
    import importlib
    OptimizationPrompt = importlib.import_module('Layer5OAO_prompt_optimization').OptimizationPrompt
except ImportError:
    OptimizationPrompt = None


class OptimizationEngine:
    def __init__(self, config=None):
        if config is None and get_config:
            try:
                config = get_config()
            except Exception:
                config = None
        self.config = config
        self.logger = Logger(__name__) if Logger else None
        
        # Setup directories
        project_root = Path(__file__).resolve().parent.parent.parent
        self.base_dir = project_root / "data" / "Layer5OAO"
        self.feedback_dir = self.base_dir / "feedback_collection"
        self.log_dir = self.base_dir / "system_log_collection_json"
        self.reports_dir = self.base_dir / "LLM_suggestion_reports"
        self.parameters_file = self.base_dir / "optimization_parameters.json"
        for dir_path in [self.feedback_dir, self.log_dir, self.reports_dir]:
            dir_path.mkdir(parents=True, exist_ok=True)
        
        self.optimization_params = self._load_optimization_parameters()
        metadata = self.optimization_params.get("optimization_metadata", {})
        self.optimization_threshold = metadata.get("optimization_cycle_threshold", 10)
    
    def _load_optimization_parameters(self) -> Dict[str, Any]:
        """Load optimization parameters from JSON file."""
        if self.parameters_file.exists():
            try:
                return json.loads(self.parameters_file.read_text(encoding='utf-8'))
            except Exception as e:
                if self.logger:
                    self.logger.error(f"Failed to load optimization parameters: {e}")
        return {}
    
    def count_annotation_files(self) -> int:
        """Count expert annotation files (excluding template and sample)."""
        if not self.feedback_dir.exists():
            return 0
        return sum(1 for f in self.feedback_dir.glob("*.json") 
                   if "template" not in f.name.lower() and "sample" not in f.name.lower())
    
    def load_expert_annotations(self, limit: Optional[int] = None) -> List[Dict[str, Any]]:
        """Load expert annotation files."""
        if not self.feedback_dir.exists():
            return []
        
        annotations = []
        for f in sorted(self.feedback_dir.glob("*.json")):
            if "template" in f.name.lower() or "sample" in f.name.lower():
                continue
            try:
                annotations.append(json.loads(f.read_text(encoding='utf-8')))
                if limit and len(annotations) >= limit:
                    break
            except Exception as e:
                if self.logger:
                    self.logger.warning(f"Failed to load annotation file {f}: {e}")
        return annotations
    
    def load_system_logs(self, task_ids: Optional[List[str]] = None, timestamps: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        """Load system log files (JSON format) matched by task_id or timestamp."""
        if not self.log_dir.exists():
            return []
        
        logs = []
        for f in sorted(self.log_dir.glob("*.json")):
            if "sample" in f.name.lower() or "template" in f.name.lower():
                continue
            
            # Extract timestamp from filename
            timestamp_str = f.name.replace("_system_log.json", "") if "_system_log.json" in f.name else None
            
            # Filter by timestamps if specified
            if timestamps and timestamp_str:
                if not any(timestamp_str == ts or timestamp_str.startswith(ts[:8]) for ts in timestamps):
                    continue
            
            try:
                data = json.loads(f.read_text(encoding='utf-8'))
                if timestamp_str and "timestamp" not in data:
                    data["timestamp"] = timestamp_str
                
                # Filter by task_ids if specified
                if task_ids:
                    log_task_id = data.get("task_id", "")
                    if not log_task_id or log_task_id not in task_ids:
                        if not timestamp_str or not any(ts in tid or tid in ts for tid in task_ids for ts in [timestamp_str]):
                            continue
                
                logs.append(data)
            except Exception as e:
                if self.logger:
                    self.logger.warning(f"Failed to load JSON log file {f}: {e}")
        return logs
    
    
    def match_annotations_with_logs(self, annotations: List[Dict[str, Any]], logs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Match annotations with logs by task_id or timestamp."""
        log_by_task_id = {log.get("task_id"): log for log in logs if log.get("task_id")}
        log_by_timestamp = {log.get("timestamp"): log for log in logs if log.get("timestamp")}
        
        matched = []
        for ann in annotations:
            task_id = ann.get("task_id", "")
            log = {}
            
            # Try task_id match first
            if task_id and task_id in log_by_task_id:
                log = log_by_task_id[task_id]
            else:
                # Extract timestamp from task_id or annotation timestamp field
                ann_timestamp = None
                if task_id:
                    match = re.search(r'(\d{8}_\d{6})', task_id)
                    if match:
                        ann_timestamp = match.group(1)
                
                if not ann_timestamp:
                    ann_ts_iso = ann.get("timestamp", "")
                    if ann_ts_iso:
                        try:
                            dt = datetime.fromisoformat(ann_ts_iso.replace('Z', '+00:00'))
                            ann_timestamp = dt.strftime("%Y%m%d_%H%M%S")
                        except:
                            pass
                
                if ann_timestamp:
                    if ann_timestamp in log_by_timestamp:
                        log = log_by_timestamp[ann_timestamp]
                    else:
                        # Try partial match (same date)
                        for log_ts, log_data in log_by_timestamp.items():
                            if log_ts and log_ts[:8] == ann_timestamp[:8]:
                                log = log_data
                                break
            
            matched.append({"annotation": ann, "log": log})
        return matched
    
    def _extract_timestamps(self, annotations: List[Dict[str, Any]]) -> List[str]:
        """Extract timestamps from annotations."""
        timestamps = []
        for ann in annotations:
            task_id = ann.get("task_id", "")
            if task_id:
                match = re.search(r'(\d{8}_\d{6})', task_id)
                if match:
                    timestamps.append(match.group(1))
            ann_ts = ann.get("timestamp", "")
            if ann_ts:
                try:
                    dt = datetime.fromisoformat(ann_ts.replace('Z', '+00:00'))
                    ts_str = dt.strftime("%Y%m%d_%H%M%S")
                    if ts_str not in timestamps:
                        timestamps.append(ts_str)
                except:
                    pass
        return timestamps
    
    def run_optimization_analysis(self) -> Optional[Dict[str, Any]]:
        """Run one optimization analysis cycle."""
        if self.logger:
            self.logger.info("Starting optimization analysis cycle")
        
        annotations = self.load_expert_annotations()
        if not annotations:
            if self.logger:
                self.logger.warning("No expert annotations found, skipping analysis")
            return None
        
        # Extract task IDs and timestamps for log matching
        task_ids = [ann.get("task_id") for ann in annotations if ann.get("task_id")]
        timestamps = self._extract_timestamps(annotations)
        logs = self.load_system_logs(task_ids=task_ids, timestamps=timestamps if timestamps else None)
        matched_data = self.match_annotations_with_logs(annotations, logs)
        
        # Build prompt
        if not OptimizationPrompt:
            if self.logger:
                self.logger.error("OptimizationPrompt module not available")
            return None
        
        metadata = self.optimization_params.get("optimization_metadata", {})
        prompt = OptimizationPrompt().build_prompt(
            expert_annotations=[m["annotation"] for m in matched_data],
            system_logs=[m["log"] for m in matched_data],
            current_parameters=self.optimization_params,
            optimization_metadata={
                "total_optimization_cycles": metadata.get("total_optimization_cycles", 0),
                "sample_size": len(annotations)
            }
        )
        
        # Call LLM
        if not get_llm_client:
            if self.logger:
                self.logger.error("LLM client not available")
            return None
        
        try:
            if self.logger:
                self.logger.info("Calling GPT (LLM) for optimization analysis...")
            response = get_llm_client().call_json(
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
        """Save LLM optimization analysis report to file."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        timestamp_dir = self.reports_dir / timestamp
        timestamp_dir.mkdir(parents=True, exist_ok=True)
        report_path = timestamp_dir / f"optimization_report_{timestamp}.json"
        
        try:
            report_path.write_text(json.dumps(analysis_result, indent=2, ensure_ascii=False), encoding='utf-8')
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
            self.parameters_file.write_text(json.dumps(self.optimization_params, indent=2, ensure_ascii=False), encoding='utf-8')
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to update optimization metadata: {e}")
    
    def check_and_run_optimization(self) -> bool:
        """Check if threshold is reached and run analysis if so."""
        file_count = self.count_annotation_files()
        if self.logger:
            self.logger.info(f"Current annotation file count: {file_count}, threshold: {self.optimization_threshold}")
        
        if file_count > 0 and file_count % self.optimization_threshold == 0:
            if self.logger:
                self.logger.info(f"Optimization threshold reached ({file_count} files). Running analysis...")
            result = self.run_optimization_analysis()
            if result:
                report_path = self.save_optimization_report(result)
                self.update_optimization_metadata()
                if self.logger:
                    self.logger.info(f"Optimization cycle completed. Report saved to: {report_path}")
                return True
            else:
                if self.logger:
                    self.logger.warning("Optimization analysis returned no result")
        return False
    
    def run_continuous_monitoring(self, check_interval_seconds: int = 60):
        """Run continuous monitoring loop (for background service)."""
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
    """Main flow for independent testing of Layer5OAO Optimization Engine."""
    print("=" * 60)
    print("Layer5OAO Optimization Engine Test")
    print("=" * 60)
    
    # Test 1: Engine initialization
    print("\n[Test 1] Engine Initialization")
    try:
        engine = OptimizationEngine()
        print("  ✓ Engine initialized successfully")
        print(f"  Feedback directory: {engine.feedback_dir}")
        print(f"  Log directory: {engine.log_dir}")
        print(f"  Reports directory: {engine.reports_dir}")
        print(f"  Optimization threshold: {engine.optimization_threshold} files")
    except Exception as e:
        print(f"  ✗ Error initializing engine: {e}")
        return
    
    # Test 2: Count annotation files
    print("\n[Test 2] Annotation File Count")
    try:
        file_count = engine.count_annotation_files()
        print(f"  Current annotation files: {file_count}")
    except Exception as e:
        print(f"  ✗ Error counting files: {e}")
    
    # Test 3: Load annotations
    print("\n[Test 3] Load Expert Annotations")
    try:
        annotations = engine.load_expert_annotations(limit=5)
        print(f"  Loaded {len(annotations)} annotation(s) (limit: 5)")
        if annotations:
            print(f"  Sample task_id: {annotations[0].get('task_id', 'N/A')}")
    except Exception as e:
        print(f"  ✗ Error loading annotations: {e}")
    
    # Test 4: Load system logs
    print("\n[Test 4] Load System Logs")
    try:
        logs = engine.load_system_logs()
        print(f"  Loaded {len(logs)} log file(s)")
        if logs:
            print(f"  Sample log keys: {list(logs[0].keys())[:5]}")
    except Exception as e:
        print(f"  ✗ Error loading logs: {e}")
    
    # Test 5: Match annotations with logs
    print("\n[Test 5] Match Annotations with Logs")
    try:
        annotations = engine.load_expert_annotations(limit=10)
        logs = engine.load_system_logs()
        matched = engine.match_annotations_with_logs(annotations, logs)
        print(f"  Matched {len(matched)} pairs")
        matched_count = sum(1 for m in matched if m.get("log"))
        print(f"  Successfully matched: {matched_count}/{len(matched)}")
    except Exception as e:
        print(f"  ✗ Error matching: {e}")
    
    # Test 6: Check threshold
    print("\n[Test 6] Threshold Check")
    try:
        file_count = engine.count_annotation_files()
        threshold_reached = file_count > 0 and file_count % engine.optimization_threshold == 0
        print(f"  File count: {file_count}, Threshold: {engine.optimization_threshold}")
        print(f"  Threshold reached: {threshold_reached}")
        if not threshold_reached:
            files_needed = engine.optimization_threshold - (file_count % engine.optimization_threshold)
            print(f"  Files needed: {files_needed}")
    except Exception as e:
        print(f"  ✗ Error checking threshold: {e}")
    
    # Test 7: Module availability
    print("\n[Test 7] Module Availability")
    print(f"  OptimizationPrompt: {OptimizationPrompt is not None}")
    print(f"  get_llm_client: {get_llm_client is not None}")
    print(f"  Logger: {Logger is not None}")
    
    print("\n" + "=" * 60)
    print("All tests completed!")
    print("Note: To run full optimization analysis, ensure:")
    print("  1. Annotation files are available")
    print("  2. Threshold is reached or use force_run=True")
    print("  3. LLM client is properly configured")
    print("=" * 60)


if __name__ == "__main__":
    main()


