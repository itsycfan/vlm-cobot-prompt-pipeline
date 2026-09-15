"""Layer 5 OAO GUI Service: Connects Optimization Panel with Layer5OAO core, handles optimization analysis workflow triggered by GUI button clicks."""

import sys
import json
import shutil
import traceback
import threading
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any

sys.path.insert(0, str(Path(__file__).parent))

try:
    from PyQt5.QtCore import QObject, pyqtSignal, QTimer
    from PyQt5.QtWidgets import QApplication
    PYQT5_AVAILABLE = True
except ImportError:
    PYQT5_AVAILABLE = False
    class QObject:
        pass
    class pyqtSignal:
        def __init__(self, *args):
            pass

try:
    import importlib
    Logger = importlib.import_module('infra_log').Logger
except ImportError:
    Logger = None

try:
    from Layer5OAO_core import Layer5OAOCore
except ImportError:
    Layer5OAOCore = None


if PYQT5_AVAILABLE:
    class GUIUpdateSignals(QObject):
        update_status = pyqtSignal(str)
        update_result_report = pyqtSignal(str)
        update_optimization_params = pyqtSignal(str)
        enable_button = pyqtSignal(bool)
else:
    class GUIUpdateSignals:
        def __init__(self):
            pass
        def connect(self, *args, **kwargs):
            pass
        def emit(self, *args, **kwargs):
            pass


class Layer5OAOGUIService:
    def __init__(self, optimization_panel, config=None):
        self.optimization_panel = optimization_panel
        self.config = config
        self.logger = Logger(__name__) if Logger else None
        self.current_results: Optional[Dict[str, Any]] = None
        self.is_analyzing = False
        
        # Initialize core
        self.core = None
        if Layer5OAOCore:
            try:
                self.core = Layer5OAOCore(config=config)
            except Exception as e:
                if self.logger:
                    self.logger.error(f"Error initializing Layer5OAOCore: {e}")
        else:
            if self.logger:
                self.logger.warning("Layer5OAOCore not available")
        
        # Setup reports directory
        project_root = Path(__file__).resolve().parent.parent.parent
        self.base_reports_dir = project_root / "data" / "Layer5OAO" / "LLM_suggestion_reports"
        self.base_reports_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup thread-safe GUI signals
        self.gui_signals = None
        if PYQT5_AVAILABLE:
            try:
                app = QApplication.instance()
                if app:
                    self.gui_signals = GUIUpdateSignals()
                    self.gui_signals.update_status.connect(self._update_status)
                    self.gui_signals.update_result_report.connect(self._update_result_report)
                    self.gui_signals.update_optimization_params.connect(self._update_optimization_params)
                    self.gui_signals.enable_button.connect(self._enable_button)
            except Exception:
                pass
        
        self._connect_signals()
        if PYQT5_AVAILABLE:
            try:
                QTimer.singleShot(500, self._connect_signals)
            except Exception:
                pass
        
        self._update_status("Ready")
    
    def _connect_signals(self):
        """Connect GUI button signals to service methods."""
        if not self.optimization_panel:
            return
        if hasattr(self.optimization_panel, 'start_analysis_btn') and self.optimization_panel.start_analysis_btn:
            self.optimization_panel.start_analysis_btn.clicked.connect(self._on_start_analysis_clicked)
        if hasattr(self.optimization_panel, 'confirm_optimization_btn') and self.optimization_panel.confirm_optimization_btn:
            self.optimization_panel.confirm_optimization_btn.clicked.connect(self._on_confirm_optimization_clicked)
    
    def _on_start_analysis_clicked(self):
        """Handle Start System Analysis button click."""
        if self.is_analyzing or not self.core:
            if not self.core:
                self._update_status_safe("Error: Core not initialized")
                self._update_result_report_safe("Error: Layer5OAO core not available")
            return
        
        self._enable_button_safe(False)
        self._update_status_safe("Analyzing...")
        self._update_result_report_safe("Starting optimization analysis...\n\nPlease wait, this may take a few minutes.")
        threading.Thread(target=self._run_analysis_workflow, daemon=True).start()
    
    def _run_analysis_workflow(self):
        """Run optimization analysis workflow in separate thread."""
        self.is_analyzing = True
        try:
            result = self.core.run_full_optimization_workflow(force_run=True)
            if result.get("success"):
                self.current_results = result
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                timestamp_dir = self.base_reports_dir / timestamp
                timestamp_dir.mkdir(parents=True, exist_ok=True)
                try:
                    self._save_results_to_timestamped_folder(result, timestamp_dir)
                except Exception as e:
                    if self.logger:
                        self.logger.error(f"Error saving results: {e}")
                try:
                    self._update_gui_with_results(result)
                    self._update_status_safe(f"Completed ({timestamp})")
                except Exception:
                    self._update_status_safe("Completed (GUI update error)")
            else:
                error_msg = result.get("error", "Unknown error")
                self._update_status_safe(f"Error: {error_msg}")
                self._update_result_report_safe(f"Analysis failed:\n\n{error_msg}")
        except Exception as e:
            error_msg = f"Exception during analysis: {str(e)}"
            if self.logger:
                self.logger.error(f"{error_msg}\n{traceback.format_exc()}")
            try:
                self._update_status_safe(f"Error: {str(e)}")
                self._update_result_report_safe(f"Analysis error:\n\n{error_msg}")
            except Exception:
                pass
        finally:
            self.is_analyzing = False
            self._enable_button_safe(True)
    
    def _save_results_to_timestamped_folder(self, result: Dict[str, Any], timestamp_dir: Path):
        """Save all analysis results to timestamped subfolder."""
        try:
            # Copy reports if available
            for key in ["report_path", "detailed_report_path"]:
                if result.get(key):
                    source_path = Path(result[key])
                    if source_path.exists():
                        shutil.copy2(source_path, timestamp_dir / source_path.name)
            
            # Save complete result, recommendations, and summary
            (timestamp_dir / "complete_analysis_result.json").write_text(
                json.dumps(result, indent=2, ensure_ascii=False), encoding='utf-8')
            if result.get("recommendations"):
                (timestamp_dir / "recommendations_summary.json").write_text(
                    json.dumps(result["recommendations"], indent=2, ensure_ascii=False), encoding='utf-8')
            if result.get("summary"):
                (timestamp_dir / "analysis_summary.json").write_text(
                    json.dumps(result["summary"], indent=2, ensure_ascii=False), encoding='utf-8')
            
            # Create README
            summary = result.get('summary', {})
            readme_content = f"""{"=" * 80}
Layer5OAO Optimization Analysis Results
{"=" * 80}

Analysis Timestamp: {summary.get('analysis_timestamp', 'N/A')}
Status: {'Success' if result.get('success') else 'Failed'}
Total Recommendations: {len(result.get('recommendations', []))}

Files in this directory:
  - complete_analysis_result.json: Complete analysis result
  - recommendations_summary.json: Parameter recommendations
  - analysis_summary.json: Analysis summary statistics
"""
            if result.get("report_path"):
                readme_content += f"  - {Path(result['report_path']).name}: GPT analysis JSON report\n"
            if result.get("detailed_report_path"):
                readme_content += f"  - {Path(result['detailed_report_path']).name}: Detailed Markdown report\n"
            readme_content += "\n" + "=" * 80 + "\n"
            (timestamp_dir / "README.txt").write_text(readme_content, encoding='utf-8')
        except Exception as e:
            if self.logger:
                self.logger.error(f"Error saving results: {e}")
    
    def _update_gui_with_results(self, result: Dict[str, Any]):
        """Update GUI display with analysis results (thread-safe)."""
        try:
            self._update_result_report_safe(self._format_result_report(result))
            self._update_optimization_params_safe(self._format_optimization_parameters(result))
        except Exception as e:
            if self.logger:
                self.logger.error(f"Error updating GUI: {e}")
    
    def _format_result_report(self, result: Dict[str, Any]) -> str:
        """Format analysis result for display in result report text area."""
        try:
            if not result.get("success"):
                return f"Analysis Failed\n{'=' * 60}\nError: {result.get('error', 'Unknown error')}"
            
            lines = ["Optimization Analysis Report", "=" * 60, ""]
            summary = result.get("summary", {})
            
            # Executive Summary
            lines.append("Executive Summary:")
            lines.append(f"  • Analysis Timestamp: {summary.get('analysis_timestamp', 'N/A')}")
            try:
                lines.append(f"  • Data Quality Score: {float(summary.get('data_quality_score', 0.0)):.2f}/1.0")
            except:
                lines.append("  • Data Quality Score: N/A")
            try:
                lines.append(f"  • Sample Size: {int(summary.get('sample_size', 0))} tasks")
            except:
                lines.append("  • Sample Size: N/A")
            lines.append(f"  • Confidence Level: {summary.get('confidence_level', 'Unknown')}")
            try:
                lines.append(f"  • Total Recommendations: {int(summary.get('total_recommendations', 0))}")
                lines.append(f"    - High Priority: {int(summary.get('high_priority_count', 0))}")
                lines.append(f"    - Medium Priority: {int(summary.get('medium_priority_count', 0))}")
                lines.append(f"    - Low Priority: {int(summary.get('low_priority_count', 0))}")
            except:
                lines.append("  • Total Recommendations: N/A")
            lines.append("")
            
            # Performance Summary
            perf = summary.get("performance_summary", {})
            if perf:
                lines.append("Performance Summary:")
                if "decision_layer" in perf:
                    dl = perf["decision_layer"]
                    lines.extend([
                        "  Decision Layer:",
                        f"    • Overall Accuracy: {(float(dl.get('overall_accuracy') or 0.0)):.1%}",
                        f"    • False Positive Rate: {(float(dl.get('false_positive_rate') or 0.0)):.1%}",
                        f"    • False Negative Rate: {(float(dl.get('false_negative_rate') or 0.0)):.1%}"
                    ])
                if "vision_layer" in perf:
                    vl = perf["vision_layer"]
                    lines.extend([
                        "  Vision Layer:",
                        f"    • Localization Success Rate: {(float(vl.get('localization_success_rate') or 0.0)):.1%}"
                    ])
                if "execution_layer" in perf:
                    el = perf["execution_layer"]
                    lines.extend([
                        "  Execution Layer:",
                        f"    • Average Execution Time: {(float(el.get('average_execution_time_seconds') or 0.0)):.2f}s"
                    ])
                lines.append("")
            
            # Insights and Next Steps
            if summary.get("insights"):
                lines.append("Key Insights:")
                lines.extend([f"  {i}. {str(insight)}" for i, insight in enumerate(summary["insights"], 1)])
                lines.append("")
            if summary.get("next_steps"):
                lines.append("Recommended Next Steps:")
                lines.extend([f"  {i}. {str(step)}" for i, step in enumerate(summary["next_steps"], 1)])
                lines.append("")
            
            # File Locations
            lines.append("Report Files:")
            if result.get("report_path"):
                lines.append(f"  • JSON Report: {result['report_path']}")
            if result.get("detailed_report_path"):
                lines.append(f"  • Detailed Report: {result['detailed_report_path']}")
                lines.append(f"  • All Results: {Path(result['detailed_report_path']).parent}")
            
            return "\n".join(lines)
        except Exception as e:
            if self.logger:
                self.logger.error(f"Error formatting report: {e}")
            return f"Error formatting report: {str(e)}"
    
    def _format_optimization_parameters(self, result: Dict[str, Any]) -> str:
        """Format optimization parameter recommendations for display."""
        try:
            recommendations = result.get("recommendations", [])
            if not recommendations:
                return "No parameter recommendations generated."
            
            lines = ["Parameter Optimization Recommendations:", "=" * 60, ""]
            for i, rec in enumerate(recommendations, 1):
                try:
                    lines.extend([
                        f"{i}. {rec.get('parameter_name', 'Unknown')} [{rec.get('priority', 'Medium')} Priority]",
                        f"   Layer: {rec.get('layer', 'Unknown')}",
                        f"   Current: {rec.get('current_value', 'N/A')} → Recommended: {rec.get('recommended_value', 'N/A')}"
                    ])
                    try:
                        adj_mag = float(rec.get('adjustment_magnitude_percent', 0.0))
                        lines.append(f"   Adjustment: {rec.get('adjustment_direction', 'Unknown')} ({adj_mag:.1f}%)")
                    except:
                        lines.append(f"   Adjustment: {rec.get('adjustment_direction', 'Unknown')}")
                    
                    expected_impact = rec.get("expected_impact", {})
                    if expected_impact:
                        try:
                            improvement = float(expected_impact.get('improvement_percent', 0.0))
                            lines.extend([
                                f"   Expected Impact: {expected_impact.get('metric_name', 'N/A')}",
                                f"     Current: {expected_impact.get('current_value', 'N/A')}",
                                f"     Expected: {expected_impact.get('expected_value', 'N/A')}",
                                f"     Improvement: {improvement:.1f}%"
                            ])
                        except:
                            pass
                    lines.append("")
                except Exception:
                    lines.extend([f"{i}. [Error formatting recommendation]", ""])
            
            return "\n".join(lines)
        except Exception as e:
            if self.logger:
                self.logger.error(f"Error formatting parameters: {e}")
            return f"Error formatting parameters: {str(e)}"
    
    def _update_result_report(self, text: str):
        """Update result report text area (direct, for use in GUI thread)."""
        try:
            if hasattr(self.optimization_panel, 'result_report_text') and self.optimization_panel.result_report_text:
                self.optimization_panel.result_report_text.setPlainText(str(text))
        except Exception:
            pass
    
    def _update_result_report_safe(self, text: str):
        """Thread-safe update of result report text area."""
        if self.gui_signals:
            try:
                self.gui_signals.update_result_report.emit(text)
            except Exception:
                self._update_via_timer(self._update_result_report, text)
        else:
            self._update_via_timer(self._update_result_report, text)
    
    def _update_optimization_params(self, text: str):
        """Update optimization parameters text area (direct, for use in GUI thread)."""
        try:
            if hasattr(self.optimization_panel, 'optimization_params_text') and self.optimization_panel.optimization_params_text:
                self.optimization_panel.optimization_params_text.setPlainText(str(text))
        except Exception:
            pass
    
    def _update_optimization_params_safe(self, text: str):
        """Thread-safe update of optimization parameters text area."""
        if self.gui_signals:
            try:
                self.gui_signals.update_optimization_params.emit(text)
            except Exception:
                self._update_via_timer(self._update_optimization_params, text)
        else:
            self._update_via_timer(self._update_optimization_params, text)
    
    def _update_status(self, status: str):
        """Update optimization status label (direct, for use in GUI thread)."""
        try:
            if hasattr(self.optimization_panel, 'optimization_status_label') and self.optimization_panel.optimization_status_label:
                self.optimization_panel.optimization_status_label.setText(f"Status: {status}")
        except Exception:
            pass
    
    def _update_status_safe(self, status: str):
        """Thread-safe update of optimization status label."""
        if self.gui_signals:
            try:
                self.gui_signals.update_status.emit(status)
            except Exception:
                self._update_via_timer(self._update_status, status)
        else:
            self._update_via_timer(self._update_status, status)
    
    def _enable_button(self, enabled: bool):
        """Enable/disable start analysis button (direct, for use in GUI thread)."""
        try:
            if hasattr(self.optimization_panel, 'start_analysis_btn') and self.optimization_panel.start_analysis_btn:
                self.optimization_panel.start_analysis_btn.setEnabled(enabled)
        except Exception:
            pass
    
    def _enable_button_safe(self, enabled: bool):
        """Thread-safe enable/disable of start analysis button."""
        if self.gui_signals:
            try:
                self.gui_signals.enable_button.emit(enabled)
            except Exception:
                self._update_via_timer(self._enable_button, enabled)
        else:
            self._update_via_timer(self._enable_button, enabled)
    
    def _update_via_timer(self, func, *args):
        """Generic thread-safe update using QTimer."""
        if PYQT5_AVAILABLE:
            try:
                app = QApplication.instance()
                if app:
                    QTimer.singleShot(0, lambda: func(*args))
                else:
                    func(*args)
            except Exception:
                func(*args)
        else:
            func(*args)
    
    def _on_confirm_optimization_clicked(self):
        """Handle Confirm Optimization button click."""
        if self.current_results and self.current_results.get("success"):
            if self.logger:
                self.logger.info("Optimization confirmed by user")


def main():
    """Main flow for independent testing of Layer5OAO GUI Service."""
    print("=" * 60)
    print("Layer5OAO GUI Service Test")
    print("=" * 60)
    
    # Test 1: Module imports
    print("\n[Test 1] Module Imports")
    print(f"  Layer5OAOCore available: {Layer5OAOCore is not None}")
    print(f"  PyQt5 available: {PYQT5_AVAILABLE}")
    print(f"  Logger available: {Logger is not None}")
    
    # Test 2: Create mock optimization panel
    print("\n[Test 2] Mock Optimization Panel")
    try:
        from PyQt5.QtWidgets import QApplication, QWidget, QPushButton, QTextEdit, QLabel
        from PyQt5.QtCore import Qt
        
        app = QApplication([]) if not QApplication.instance() else QApplication.instance()
        
        class MockOptimizationPanel:
            def __init__(self):
                self.start_analysis_btn = QPushButton("Start System Analysis")
                self.confirm_optimization_btn = QPushButton("Confirm Optimization")
                self.result_report_text = QTextEdit()
                self.optimization_params_text = QTextEdit()
                self.optimization_status_label = QLabel("Status: -")
        
        mock_panel = MockOptimizationPanel()
        print("  ✓ Mock panel created successfully")
        
        # Test 3: Initialize service
        print("\n[Test 3] Service Initialization")
        try:
            service = Layer5OAOGUIService(mock_panel)
            print("  ✓ Service initialized successfully")
            print(f"  Core available: {service.core is not None}")
            print(f"  Reports directory: {service.base_reports_dir}")
            
            # Test 4: Check status
            print("\n[Test 4] Status Check")
            if service.core:
                status = service.core.get_optimization_status()
                print(f"  Annotation files: {status['annotation_file_count']}")
                print(f"  Threshold: {status['optimization_threshold']}")
                print(f"  Threshold reached: {status['threshold_reached']}")
            else:
                print("  ⚠ Core not available, cannot check status")
            
            # Test 5: Signal connections
            print("\n[Test 5] Signal Connections")
            try:
                start_connected = service.optimization_panel.start_analysis_btn.receivers(service.optimization_panel.start_analysis_btn.clicked) > 0
                confirm_connected = service.optimization_panel.confirm_optimization_btn.receivers(service.optimization_panel.confirm_optimization_btn.clicked) > 0
                print(f"  Start button connected: {start_connected}")
                print(f"  Confirm button connected: {confirm_connected}")
            except Exception:
                print("  Signal connection check skipped (PyQt5 version compatibility)")
            
            print("\n" + "=" * 60)
            print("All tests completed successfully!")
            print("Note: To test full workflow, ensure Layer5OAOCore is properly configured.")
            print("=" * 60)
            
        except ImportError as e:
            print(f"  ✗ Import error: {e}")
        except Exception as e:
            print(f"  ✗ Error: {e}")
            traceback.print_exc()
    
    except ImportError:
        print("  ⚠ PyQt5 not available, skipping GUI tests")
        print("  Service can still be tested without GUI components")
        print("\n" + "=" * 60)


if __name__ == "__main__":
    main()

