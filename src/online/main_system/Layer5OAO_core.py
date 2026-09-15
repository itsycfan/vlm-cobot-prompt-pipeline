"""Layer 5 OAO Core: Main workflow orchestrator for parameter optimization analysis, coordinates data loading, optimization engine execution, and report generation."""

import sys
import traceback
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Any

sys.path.insert(0, str(Path(__file__).parent))

try:
    import importlib
    _log_module = importlib.import_module('infra_log')
    Logger = _log_module.Logger
except ImportError:
    Logger = None

try:
    from Layer5OAO_optimization_engine import OptimizationEngine
except ImportError:
    OptimizationEngine = None


class Layer5OAOCore:
    def __init__(self, config=None):
        self.logger = None
        if Logger:
            try:
                self.logger = Logger(__name__)
            except Exception:
                pass
        
        if not OptimizationEngine:
            if self.logger:
                self.logger.error("OptimizationEngine module not available")
            raise ImportError("OptimizationEngine module not available")
        
        self.engine = OptimizationEngine(config=config)
        project_root = Path(__file__).resolve().parent.parent.parent
        self.base_dir = project_root / "data" / "Layer5OAO"
        self.reports_dir = self.base_dir / "LLM_suggestion_reports"
        self.reports_dir.mkdir(parents=True, exist_ok=True)
    
    def run_full_optimization_workflow(self, force_run: bool = False) -> Dict[str, Any]:
        """Run complete optimization workflow: data loading, analysis, report generation."""
        if self.logger:
            self.logger.info("=" * 80)
            self.logger.info("Starting Layer5OAO Full Optimization Workflow")
            self.logger.info("=" * 80)
        
        result = {"success": False, "triggered": False, "report_path": "", "recommendations": [], "summary": {}, "error": None}
        
        try:
            # Check threshold
            if not force_run:
                file_count = self.engine.count_annotation_files()
                threshold = self.engine.optimization_threshold
                if self.logger:
                    self.logger.info(f"Current annotation files: {file_count}, Threshold: {threshold}")
                if file_count == 0:
                    if self.logger:
                        self.logger.warning("No annotation files found. Skipping optimization.")
                    result["error"] = "No annotation files found"
                    return result
                if file_count % threshold != 0:
                    files_needed = threshold - (file_count % threshold)
                    if self.logger:
                        self.logger.info(f"Threshold not reached. Need {files_needed} more file(s).")
                    result["error"] = f"Threshold not reached. Need {files_needed} more file(s)."
                    return result
            
            # Run optimization analysis
            if self.logger:
                self.logger.info("Running optimization analysis...")
            analysis_result = self.engine.run_optimization_analysis()
            if not analysis_result:
                if self.logger:
                    self.logger.error("Optimization analysis returned no result")
                result["error"] = "Optimization analysis returned no result"
                return result
            
            # Save report and extract recommendations
            if self.logger:
                self.logger.info("Saving optimization report...")
            result["report_path"] = self.engine.save_optimization_report(analysis_result)
            recommendations = self._extract_recommendations(analysis_result)
            result["recommendations"] = recommendations
            summary = self._generate_summary(analysis_result, recommendations)
            result["summary"] = summary
            self.engine.update_optimization_metadata()
            
            # Generate detailed report
            result["detailed_report_path"] = self._generate_detailed_report(analysis_result, recommendations, summary)
            result["success"] = True
            result["triggered"] = True
            
            if self.logger:
                self.logger.info("=" * 80)
                self.logger.info("Optimization Workflow Completed Successfully")
                self.logger.info(f"Report saved to: {result['report_path']}")
                self.logger.info(f"Detailed report saved to: {result['detailed_report_path']}")
                self.logger.info(f"Total recommendations: {len(recommendations)}")
                self.logger.info("=" * 80)
            
            return result
        except Exception as e:
            if self.logger:
                self.logger.error(f"Workflow error: {e}\n{traceback.format_exc()}")
            result["error"] = str(e)
            return result
    
    def _extract_recommendations(self, analysis_result: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Extract and format parameter recommendations from analysis result."""
        if "recommendations" not in analysis_result:
            return []
        
        recommendations = []
        for rec in analysis_result["recommendations"]:
            recommendations.append({
                "parameter_name": rec.get("parameter_name", "unknown"),
                "layer": rec.get("layer", "unknown"),
                "current_value": rec.get("current_value"),
                "recommended_value": rec.get("recommended_value"),
                "adjustment_direction": rec.get("adjustment_direction", "Unknown"),
                "adjustment_magnitude_percent": rec.get("adjustment_magnitude_percent", 0.0),
                "priority": rec.get("priority", "Medium"),
                "reasoning": rec.get("reasoning", ""),
                "expected_impact": rec.get("expected_impact", {}),
                "risks": rec.get("risks", {}),
                "data_evidence": rec.get("data_evidence", {})
            })
        
        # Sort by priority: High -> Medium -> Low
        priority_order = {"High": 0, "Medium": 1, "Low": 2}
        recommendations.sort(key=lambda x: priority_order.get(x["priority"], 99))
        return recommendations
    
    def _generate_summary(self, analysis_result: Dict[str, Any], recommendations: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate summary statistics from analysis result."""
        metadata = analysis_result.get("analysis_metadata", {})
        return {
            "analysis_timestamp": metadata.get("analysis_timestamp", ""),
            "data_quality_score": metadata.get("data_quality_score", 0.0),
            "sample_size": metadata.get("sample_size", 0),
            "confidence_level": metadata.get("confidence_level", "Unknown"),
            "total_recommendations": len(recommendations),
            "high_priority_count": sum(1 for r in recommendations if r["priority"] == "High"),
            "medium_priority_count": sum(1 for r in recommendations if r["priority"] == "Medium"),
            "low_priority_count": sum(1 for r in recommendations if r["priority"] == "Low"),
            "performance_summary": analysis_result.get("performance_summary", {}),
            "insights": analysis_result.get("insights", []),
            "next_steps": analysis_result.get("next_steps", [])
        }
    
    def _generate_detailed_report(self, analysis_result: Dict[str, Any], recommendations: List[Dict[str, Any]], summary: Dict[str, Any]) -> str:
        """Generate detailed human-readable optimization report."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        timestamp_dir = self.reports_dir / timestamp
        timestamp_dir.mkdir(parents=True, exist_ok=True)
        report_path = timestamp_dir / f"optimization_detailed_report_{timestamp}.md"
        
        report_lines = [
            "# Layer5OAO Parameter Optimization Analysis Report",
            "",
            f"**Generated:** {summary.get('analysis_timestamp', 'N/A')}",
            f"**Analysis Cycle:** {self.engine.optimization_params.get('optimization_metadata', {}).get('total_optimization_cycles', 0) + 1}",
            "",
            "---",
            "",
            "## Executive Summary",
            "",
            f"- **Data Quality Score:** {summary.get('data_quality_score', 0.0):.2f}/1.0",
            f"- **Sample Size:** {summary.get('sample_size', 0)} tasks",
            f"- **Confidence Level:** {summary.get('confidence_level', 'Unknown')}",
            f"- **Total Recommendations:** {summary.get('total_recommendations', 0)}",
            f"  - High Priority: {summary.get('high_priority_count', 0)}",
            f"  - Medium Priority: {summary.get('medium_priority_count', 0)}",
            f"  - Low Priority: {summary.get('low_priority_count', 0)}",
            ""
        ]
        
        # Performance Summary
        if summary.get("performance_summary"):
            report_lines.extend(["## Performance Summary", ""])
            perf = summary["performance_summary"]
            
            if "decision_layer" in perf:
                dl = perf["decision_layer"]
                report_lines.extend([
                    "### Decision Layer",
                    "",
                    f"- Overall Accuracy: {(dl.get('overall_accuracy') or 0.0):.1%}",
                    f"- False Positive Rate: {(dl.get('false_positive_rate') or 0.0):.1%}",
                    f"- False Negative Rate: {(dl.get('false_negative_rate') or 0.0):.1%}",
                    f"- Average Processing Time: {(dl.get('average_processing_time_seconds') or 0.0):.2f}s",
                    ""
                ])
            
            if "vision_layer" in perf:
                vl = perf["vision_layer"]
                report_lines.extend([
                    "### Vision Layer",
                    "",
                    f"- Localization Success Rate: {(vl.get('localization_success_rate') or 0.0):.1%}",
                    f"- Average Localization Time: {(vl.get('average_localization_time_seconds') or 0.0):.2f}s",
                    ""
                ])
            
            if "execution_layer" in perf:
                el = perf["execution_layer"]
                report_lines.extend([
                    "### Execution Layer",
                    "",
                    f"- Average Execution Time: {(el.get('average_execution_time_seconds') or 0.0):.2f}s",
                    f"- Safety Incidents: {el.get('safety_incident_count') or 0}",
                    f"- Average Joint Current Peak: {(el.get('average_joint_current_peak') or 0.0):.2f}A",
                    ""
                ])
        
        # Parameter Recommendations
        report_lines.extend(["## Parameter Optimization Recommendations", ""])
        if not recommendations:
            report_lines.append("No parameter recommendations generated.")
        else:
            for i, rec in enumerate(recommendations, 1):
                report_lines.extend([
                    f"### Recommendation {i}: {rec['parameter_name']}",
                    "",
                    f"**Layer:** {rec['layer']}",
                    f"**Priority:** {rec['priority']}",
                    "",
                    f"**Current Value:** `{rec['current_value']}`",
                    f"**Recommended Value:** `{rec['recommended_value']}`",
                    f"**Adjustment:** {rec['adjustment_direction']} ({rec['adjustment_magnitude_percent']:.1f}%)",
                    "",
                    "**Reasoning:**",
                    rec['reasoning'],
                    ""
                ])
                
                if rec.get("expected_impact"):
                    ei = rec["expected_impact"]
                    report_lines.extend([
                        "**Expected Impact:**",
                        f"- Metric: {ei.get('metric_name', 'N/A')}",
                        f"- Current: {ei.get('current_value', 'N/A')}",
                        f"- Expected: {ei.get('expected_value', 'N/A')}",
                        f"- Improvement: {ei.get('improvement_percent', 0.0):.1f}%",
                        ""
                    ])
                
                if rec.get("risks"):
                    risks = rec["risks"]
                    report_lines.extend([
                        "**Risks:**",
                        f"- Risk Level: {risks.get('risk_level', 'Unknown')}",
                        f"- Potential Side Effects: {', '.join(risks.get('potential_side_effects', []))}",
                        f"- Mitigation Strategy: {risks.get('mitigation_strategy', 'N/A')}",
                        ""
                    ])
                
                if rec.get("data_evidence"):
                    de = rec["data_evidence"]
                    report_lines.extend([
                        "**Data Evidence:**",
                        f"- Supporting Metrics: {', '.join(de.get('supporting_metrics', []))}",
                        f"- Sample Size: {de.get('sample_size', 'N/A')}",
                        f"- Confidence: {de.get('confidence', 'Unknown')}",
                        ""
                    ])
                
                report_lines.extend(["---", ""])
        
        # Insights and Next Steps
        if summary.get("insights"):
            report_lines.extend(["## Key Insights", ""])
            report_lines.extend([f"- {insight}" for insight in summary["insights"]])
            report_lines.append("")
        
        if summary.get("next_steps"):
            report_lines.extend(["## Recommended Next Steps", ""])
            report_lines.extend([f"- {step}" for step in summary["next_steps"]])
            report_lines.append("")
        
        # Write report
        try:
            report_path.write_text("\n".join(report_lines), encoding='utf-8')
            if self.logger:
                self.logger.info(f"Detailed report saved to: {report_path}")
            return str(report_path)
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to save detailed report: {e}")
            return ""
    
    def get_optimization_status(self) -> Dict[str, Any]:
        """Get current optimization status."""
        file_count = self.engine.count_annotation_files()
        threshold = self.engine.optimization_threshold
        metadata = self.engine.optimization_params.get("optimization_metadata", {})
        return {
            "annotation_file_count": file_count,
            "optimization_threshold": threshold,
            "files_until_threshold": threshold - (file_count % threshold) if file_count > 0 else threshold,
            "threshold_reached": file_count > 0 and file_count % threshold == 0,
            "last_optimization": metadata.get("last_optimization_timestamp"),
            "total_cycles": metadata.get("total_optimization_cycles", 0)
        }


def main():
    """Main flow for independent testing of Layer5OAO core workflow."""
    print("=" * 60)
    print("Layer5OAO Core Workflow Test")
    print("=" * 60)
    
    try:
        core = Layer5OAOCore()
        
        # Check status
        status = core.get_optimization_status()
        print(f"\n[Status]")
        print(f"  Annotation files: {status['annotation_file_count']}")
        print(f"  Threshold: {status['optimization_threshold']}")
        print(f"  Files until threshold: {status['files_until_threshold']}")
        print(f"  Threshold reached: {status['threshold_reached']}")
        print(f"  Total optimization cycles: {status['total_cycles']}")
        
        # Run workflow if threshold reached
        if status['threshold_reached']:
            print(f"\n[Workflow] Threshold reached! Running optimization...")
            result = core.run_full_optimization_workflow(force_run=False)
            
            if result["success"]:
                print(f"\n✓ Optimization completed successfully!")
                print(f"  Report: {result['report_path']}")
                print(f"  Detailed report: {result.get('detailed_report_path', 'N/A')}")
                print(f"  Recommendations: {len(result['recommendations'])}")
                if result['recommendations']:
                    print(f"\n  Top recommendations:")
                    for i, rec in enumerate(result['recommendations'][:3], 1):
                        print(f"    {i}. {rec['parameter_name']} ({rec['layer']}) - {rec['priority']} priority")
            else:
                print(f"\n✗ Optimization failed: {result.get('error', 'Unknown error')}")
        else:
            print(f"\n[Info] Threshold not reached.")
            print(f"  Use force_run=True to run anyway:")
            print(f"    core.run_full_optimization_workflow(force_run=True)")
        
        print("\n" + "=" * 60)
        
    except ImportError as e:
        print(f"\n✗ Import Error: {e}")
        print("  Make sure OptimizationEngine module is available.")
    except Exception as e:
        print(f"\n✗ Error: {e}")
        traceback.print_exc()
    finally:
        print("=" * 60)


if __name__ == "__main__":
    main()

