"""Layer 5 OAO Optimization Prompt: Provides professionally designed prompt for LLM-based parameter optimization analysis."""

import json
import re
from datetime import datetime
from typing import Dict, Any, List


class OptimizationPrompt:
    def __init__(self):
        self.prompt_version = "1.0"
        self.prompt_date = "2025-12-09"
    
    def build_prompt(self, expert_annotations: List[Dict[str, Any]], system_logs: List[Dict[str, Any]], 
                     current_parameters: Dict[str, Any], optimization_metadata: Dict[str, Any]) -> str:
        """Build complete optimization analysis prompt for LLM."""
        annotations_summary = self._format_annotations_summary(expert_annotations)
        logs_summary = self._format_logs_summary(system_logs)
        parameters_summary = self._format_parameters_summary(current_parameters)
        
        prompt = f"""You are an expert system optimization analyst specializing in human-robot collaborative assembly systems. Your task is to analyze system performance data and expert annotations to identify parameter optimization opportunities.

{'='*80}
SYSTEM CONTEXT
{'='*80}

This is a multi-layer assembly system with three main optimization domains:

1. **DECISION LAYER**: Semantic diagnosis using LLM-based frame comparison (PASS/FAIL decisions)
   - Key parameters: critical_threshold, score_threshold, w_spatial, key_frames, reference_video_name
   - Metrics: false_positive_rate, false_negative_rate, overall_accuracy, critical_problem_distribution

2. **VISION LAYER**: VLM-based coarse localization for target component identification
   - Key parameters: confidence_threshold, large_grid_count, vlm_temperature
   - Metrics: localization_success_rate, localization_precision, confidence_distribution

3. **EXECUTION LAYER**: Robot motion control parameters (MoveJ path planning and execution)
   - Key parameters: default_joint_acc_rad_s2
   - Metrics: execution_time, joint_current_peaks, safety_incidents, comfort_rating

Current optimization cycle: {optimization_metadata.get('total_optimization_cycles', 0) + 1}
Analysis period: {len(expert_annotations)} expert-annotated tasks
Analysis timestamp: {datetime.now().isoformat()}

{'='*80}
CURRENT PARAMETER CONFIGURATION
{'='*80}

{parameters_summary}

{'='*80}
EXPERT ANNOTATIONS SUMMARY
{'='*80}

{annotations_summary}

{'='*80}
SYSTEM LOGS SUMMARY
{'='*80}

{logs_summary}

{'='*80}
ANALYSIS TASK
{'='*80}

Analyze the provided data and identify optimization opportunities. For each parameter that should be adjusted:

1. **IDENTIFY THE PROBLEM**
   - Which parameter(s) show suboptimal performance?
   - What evidence supports this (quantified metrics from annotations/logs)?
   - What is the current performance gap (e.g., false positive rate, execution time, success rate)?

2. **QUANTIFY THE IMPACT**
   - Current metric value: [specific number]
   - Target metric value: [specific number]
   - Expected improvement: [percentage or absolute value]
   - Confidence level: [High/Medium/Low] based on data quality and sample size

3. **RECOMMEND ADJUSTMENT**
   - Parameter name: [use exact parameter key from optimization_parameters.json, e.g., "DECISION_03_score_threshold" or "VISIO_02_confidence_threshold"]
   - Layer: [decision_layer/vision_layer/execution_layer]
   - Current value: [exact current value from parameters file]
   - Recommended value: [specific recommended value within valid_range]
   - Adjustment direction: [Increase/Decrease/Change]
   - Adjustment magnitude: [small: <10%, medium: 10-25%, large: >25%]
   - Reasoning: [clear explanation linking data patterns to parameter change, reference specific metrics from annotations/logs]

4. **ASSESS RISKS**
   - Potential side effects: [what other metrics might be affected]
   - Risk level: [Low/Medium/High]
   - Mitigation strategy: [how to monitor or mitigate risks]

5. **PRIORITIZE RECOMMENDATIONS**
   - Priority: [High/Medium/Low]
   - Justification: [why this should be addressed now]

{'='*80}
EVALUATION CRITERIA
{'='*80}

Your recommendations will be evaluated based on:

1. **DATA-DRIVEN RIGOR** (40 points)
   - Clear connection between data patterns and recommendations
   - Quantified evidence (specific metrics, percentages, counts)
   - Statistical significance consideration (sample size adequacy)
   - No recommendations without supporting data

2. **PRACTICAL FEASIBILITY** (30 points)
   - Recommendations are within parameter valid ranges
   - Adjustment magnitudes are reasonable (not extreme jumps)
   - Consideration of system stability and safety constraints
   - Clear implementation path

3. **COMPREHENSIVENESS** (20 points)
   - Addresses all three layers (Decision, Vision, Execution) if relevant
   - Identifies both obvious and subtle optimization opportunities
   - Considers interactions between parameters
   - Provides context-aware recommendations (task-specific, condition-specific)

4. **CLARITY AND ACTIONABILITY** (10 points)
   - Clear, unambiguous parameter names and values
   - Specific, measurable expected outcomes
   - Well-structured, easy-to-parse output format

{'='*80}
OUTPUT FORMAT REQUIREMENTS
{'='*80}

You MUST respond with valid JSON only. Use the following structure:

{{
  "analysis_metadata": {{
    "analysis_timestamp": "ISO timestamp",
    "data_quality_score": 0.0-1.0,
    "sample_size": <number>,
    "confidence_level": "High/Medium/Low"
  }},
  "performance_summary": {{
    "decision_layer": {{
      "overall_accuracy": 0.0-1.0,
      "false_positive_rate": 0.0-1.0,
      "false_negative_rate": 0.0-1.0,
      "average_processing_time_seconds": <number>
    }},
    "vision_layer": {{
      "localization_success_rate": 0.0-1.0,
      "average_localization_time_seconds": <number>,
      "failure_rate_by_condition": {{"part_type": {{}}, "viewpoint": {{}}, "lighting": {{}}}}
    }},
    "execution_layer": {{
      "average_execution_time_seconds": <number>,
      "safety_incident_count": <number>,
      "average_joint_current_peak": <number>
    }}
  }},
  "recommendations": [
    {{
      "parameter_name": "DECISION_03_score_threshold",
      "layer": "decision_layer",
      "current_value": <current_value>,
      "recommended_value": <recommended_value>,
      "adjustment_direction": "Increase/Decrease/Change",
      "adjustment_magnitude_percent": <percentage>,
      "priority": "High/Medium/Low",
      "reasoning": "Clear explanation with data references",
      "expected_impact": {{
        "metric_name": "false_positive_rate",
        "current_value": <number>,
        "expected_value": <number>,
        "improvement_percent": <percentage>
      }},
      "risks": {{
        "risk_level": "Low/Medium/High",
        "potential_side_effects": ["list of potential issues"],
        "mitigation_strategy": "How to monitor or mitigate"
      }},
      "data_evidence": {{
        "supporting_metrics": ["list of metrics"],
        "sample_size": <number>,
        "confidence": "High/Medium/Low"
      }}
    }}
  ],
  "insights": [
    "High-level insights about system performance patterns",
    "Observations about parameter interactions",
    "Recommendations for future data collection"
  ],
  "next_steps": [
    "Specific actions to take based on recommendations",
    "Monitoring requirements",
    "A/B testing suggestions if applicable"
  ]
}}

CRITICAL REQUIREMENTS:
- Return ONLY valid JSON. No markdown, no code blocks, no additional text.
- All numbers must be actual values from the data, not placeholders.
- If insufficient data for a recommendation, set confidence to "Low" and explain why.
- Prioritize recommendations: High priority = critical issues affecting >20% of tasks.
- Be conservative: prefer small, incremental adjustments over large changes.

{'='*80}
BEGIN ANALYSIS
{'='*80}

Analyze the provided data and generate your optimization recommendations following the format above.
"""
        
        return prompt
    
    def _format_annotations_summary(self, annotations: List[Dict[str, Any]]) -> str:
        """Format expert annotations into readable summary."""
        if not annotations:
            return "No expert annotations available."
        
        summary_lines = [f"Total annotated tasks: {len(annotations)}", "", "Task-level statistics:"]
        decision_stats = {"total": 0, "pass_count": 0, "fail_count": 0, "good_quality_count": 0, 
                         "defect_count": 0, "false_positive": 0, "false_negative": 0}
        vision_stats = {"total": 0, "success_count": 0, "failure_count": 0}
        execution_stats = {"total": 0, "avg_time": 0.0, "safety_incidents": 0}
        
        for ann in annotations:
            # Decision layer stats
            if "decision_layer_annotation" in ann:
                decision_ann = ann["decision_layer_annotation"]
                decision_stats["total"] += 1
                system_decision = decision_ann.get("system_decision", "")
                final_quality = decision_ann.get("final_quality", "")
                if system_decision == "PASS":
                    decision_stats["pass_count"] += 1
                elif system_decision == "FAIL":
                    decision_stats["fail_count"] += 1
                if final_quality == "GOOD":
                    decision_stats["good_quality_count"] += 1
                    if system_decision == "FAIL":
                        decision_stats["false_negative"] += 1
                elif final_quality == "DEFECT":
                    decision_stats["defect_count"] += 1
                    if system_decision == "PASS":
                        decision_stats["false_positive"] += 1
            
            # Vision layer stats
            if "vision_layer_annotation" in ann:
                vision_ann = ann["vision_layer_annotation"]
                vision_stats["total"] += 1
                if vision_ann.get("localization_success", False):
                    vision_stats["success_count"] += 1
                else:
                    vision_stats["failure_count"] += 1
            
            # Execution layer stats
            if "execution_layer_annotation" in ann:
                exec_ann = ann["execution_layer_annotation"]
                execution_stats["total"] += 1
                execution_stats["avg_time"] += exec_ann.get("execution_time_seconds", 0.0)
                if exec_ann.get("safety_incident", False):
                    execution_stats["safety_incidents"] += 1
        
        if decision_stats["total"] > 0:
            accuracy = (decision_stats['good_quality_count'] + decision_stats['defect_count'] - 
                        decision_stats['false_positive'] - decision_stats['false_negative']) / max(decision_stats['total'], 1) * 100
            summary_lines.extend([
                "  Decision Layer:",
                f"    Total tasks: {decision_stats['total']}",
                f"    PASS: {decision_stats['pass_count']}, FAIL: {decision_stats['fail_count']}",
                f"    Final quality - GOOD: {decision_stats['good_quality_count']}, DEFECT: {decision_stats['defect_count']}",
                f"    False Positive (PASS but DEFECT): {decision_stats['false_positive']}",
                f"    False Negative (FAIL but GOOD): {decision_stats['false_negative']}",
                f"    Accuracy: {accuracy:.1f}%", ""
            ])
        
        if vision_stats["total"] > 0:
            success_rate = vision_stats['success_count'] / max(vision_stats['total'], 1) * 100
            summary_lines.extend([
                "  Vision Layer:",
                f"    Total localization attempts: {vision_stats['total']}",
                f"    Success: {vision_stats['success_count']}, Failure: {vision_stats['failure_count']}",
                f"    Success rate: {success_rate:.1f}%", ""
            ])
        
        if execution_stats["total"] > 0:
            avg_time = execution_stats["avg_time"] / max(execution_stats["total"], 1)
            summary_lines.extend([
                "  Execution Layer:",
                f"    Total executions: {execution_stats['total']}",
                f"    Average execution time: {avg_time:.2f} seconds",
                f"    Safety incidents: {execution_stats['safety_incidents']}", ""
            ])
        
        summary_lines.append("Sample task details (first 3):")
        for i, ann in enumerate(annotations[:3]):
            summary_lines.append(f"  Task {i+1}: {json.dumps(ann, indent=4, ensure_ascii=False)}")
        return "\n".join(summary_lines)
    
    def _format_logs_summary(self, logs: List[Dict[str, Any]]) -> str:
        """Format system logs into readable summary."""
        if not logs:
            return "No system logs available."
        
        summary_lines = [f"Total log entries: {len(logs)}", "", "System performance metrics:"]
        metrics = {
            "decision_avg_scores": {"safety": [], "spatial": [], "operation": [], "overall": []},
            "decision_results": {"PASS": 0, "FAIL": 0},
            "decision_critical_problems": [],
            "vision_avg_confidence": [],
            "vision_success_count": 0,
            "vision_failure_count": 0,
            "execution_avg_time": [],
            "execution_max_current": [],
            "execution_safety_incidents": 0
        }
        
        for log in logs:
            # Decision layer metrics
            if "diagnosis_result" in log:
                diag = log["diagnosis_result"]
                if "decision" in diag and diag["decision"] in metrics["decision_results"]:
                    metrics["decision_results"][diag["decision"]] += 1
                if "scores" in diag:
                    for key in metrics["decision_avg_scores"]:
                        if key in diag["scores"]:
                            metrics["decision_avg_scores"][key].append(diag["scores"][key])
                if "differences" in diag and "critical" in diag["differences"]:
                    metrics["decision_critical_problems"].append(diag["differences"]["critical"])
            
            # Vision layer metrics
            if "localization" in log:
                loc = log["localization"]
                if "points_found" in loc:
                    if loc["points_found"] > 0:
                        metrics["vision_success_count"] += 1
                    else:
                        metrics["vision_failure_count"] += 1
            
            # Extract confidence from service logs
            if "service_logs" in log:
                for service_name, service_entries in log.get("service_logs", {}).items():
                    if "Layer3SVA" in service_name:
                        for entry in service_entries:
                            content = entry.get("message", "") + " " + entry.get("content", "")
                            conf_match = re.search(r'confidence[:\s]+([\d.]+)', content, re.IGNORECASE)
                            if conf_match:
                                try:
                                    metrics["vision_avg_confidence"].append(float(conf_match.group(1)))
                                except:
                                    pass
            
            if "execution_time_seconds" in log:
                metrics["execution_avg_time"].append(log["execution_time_seconds"])
        
        # Format aggregated metrics
        if metrics["decision_avg_scores"]["overall"]:
            summary_lines.extend([
                "  Decision Layer:",
                f"    PASS: {metrics['decision_results']['PASS']}, FAIL: {metrics['decision_results']['FAIL']}"
            ])
            for key, values in metrics["decision_avg_scores"].items():
                if values:
                    summary_lines.append(f"    Average {key}_score: {sum(values) / len(values):.2f}")
            if metrics["decision_critical_problems"]:
                avg_critical = sum(metrics["decision_critical_problems"]) / len(metrics["decision_critical_problems"])
                summary_lines.append(f"    Average critical problems per task: {avg_critical:.2f}")
        
        if metrics["vision_success_count"] + metrics["vision_failure_count"] > 0:
            total_vision = metrics["vision_success_count"] + metrics["vision_failure_count"]
            success_rate = metrics["vision_success_count"] / total_vision
            summary_lines.extend([
                "  Vision Layer:",
                f"    Success: {metrics['vision_success_count']}, Failure: {metrics['vision_failure_count']}",
                f"    Success rate: {success_rate:.1%}"
            ])
            if metrics["vision_avg_confidence"]:
                avg_conf = sum(metrics["vision_avg_confidence"]) / len(metrics["vision_avg_confidence"])
                summary_lines.append(f"    Average confidence: {avg_conf:.2f}")
        
        if metrics["execution_avg_time"]:
            avg_time = sum(metrics["execution_avg_time"]) / len(metrics["execution_avg_time"])
            summary_lines.append(f"  Execution Layer - Average execution time: {avg_time:.2f}s")
        if metrics["execution_max_current"]:
            summary_lines.append(f"  Execution Layer - Peak joint current: {max(metrics['execution_max_current']):.2f}A")
        
        # Add sample log details
        summary_lines.extend(["", "Sample log details (first 2, key sections):"])
        for i, log in enumerate(logs[:2]):
            summary_lines.append(f"  Log {i+1}:")
            if "task_id" in log:
                summary_lines.append(f"    Task ID: {log['task_id']}")
            if "diagnosis_result" in log:
                diag = log["diagnosis_result"]
                summary_lines.append(f"    Decision: {diag.get('decision', 'N/A')}")
                if "scores" in diag:
                    summary_lines.append(f"    Scores: {json.dumps(diag['scores'], indent=6)}")
            if "localization" in log:
                summary_lines.append(f"    Localization points found: {log['localization'].get('points_found', 0)}")
        return "\n".join(summary_lines)
    
    def _format_parameters_summary(self, parameters: Dict[str, Any]) -> str:
        """Format current parameters into readable summary."""
        summary_lines = []
        skip_keys = {"optimization_metadata", "version", "last_updated", "description"}
        for layer_name, layer_data in parameters.items():
            if layer_name in skip_keys:
                continue
            summary_lines.append(f"{layer_name.upper().replace('_', ' ')}:")
            if "parameters" in layer_data:
                for param_name, param_info in layer_data["parameters"].items():
                    if isinstance(param_info, dict) and "current_default" in param_info:
                        summary_lines.append(
                            f"  {param_info.get('parameter_name', param_name)}: {param_info['current_default']} "
                            f"({param_info.get('type', 'unknown')}, {param_info.get('unit', 'N/A')})"
                        )
            summary_lines.append("")
        return "\n".join(summary_lines)


def main():
    """Main flow for independent testing of Layer5OAO Optimization Prompt."""
    print("=" * 60)
    print("Layer5OAO Optimization Prompt Test")
    print("=" * 60)
    
    # Test 1: Initialize prompt manager
    print("\n[Test 1] Prompt Manager Initialization")
    try:
        prompt_manager = OptimizationPrompt()
        print("  ✓ OptimizationPrompt initialized successfully")
        print(f"  Version: {prompt_manager.prompt_version}")
        print(f"  Date: {prompt_manager.prompt_date}")
    except Exception as e:
        print(f"  ✗ Error initializing: {e}")
        return
    
    # Test 2: Format annotations summary
    print("\n[Test 2] Format Annotations Summary")
    try:
        sample_annotations = [
            {
                "task_id": "task_20241218_120530",
                "decision_layer_annotation": {
                    "system_decision": "PASS",
                    "final_quality": "GOOD"
                },
                "vision_layer_annotation": {
                    "localization_success": True
                },
                "execution_layer_annotation": {
                    "execution_time_seconds": 12.5,
                    "safety_incident": False
                }
            }
        ]
        annotations_summary = prompt_manager._format_annotations_summary(sample_annotations)
        print(f"  ✓ Annotations summary formatted ({len(annotations_summary)} chars)")
        print(f"  Preview: {annotations_summary[:100]}...")
    except Exception as e:
        print(f"  ✗ Error formatting annotations: {e}")
    
    # Test 3: Format logs summary
    print("\n[Test 3] Format Logs Summary")
    try:
        sample_logs = [
            {
                "task_id": "task_20241218_120530",
                "diagnosis_result": {
                    "decision": "PASS",
                    "scores": {"safety": 85, "spatial": 80, "operation": 90, "overall": 85}
                },
                "localization": {"points_found": 3},
                "execution_time_seconds": 12.5
            }
        ]
        logs_summary = prompt_manager._format_logs_summary(sample_logs)
        print(f"  ✓ Logs summary formatted ({len(logs_summary)} chars)")
        print(f"  Preview: {logs_summary[:100]}...")
    except Exception as e:
        print(f"  ✗ Error formatting logs: {e}")
    
    # Test 4: Format parameters summary
    print("\n[Test 4] Format Parameters Summary")
    try:
        sample_parameters = {
            "decision_layer": {
                "parameters": {
                    "DECISION_03_score_threshold": {
                        "parameter_name": "Score Threshold",
                        "current_default": 70.0,
                        "type": "float",
                        "unit": "percentage"
                    }
                }
            }
        }
        parameters_summary = prompt_manager._format_parameters_summary(sample_parameters)
        print(f"  ✓ Parameters summary formatted ({len(parameters_summary)} chars)")
        print(f"  Preview: {parameters_summary[:100]}...")
    except Exception as e:
        print(f"  ✗ Error formatting parameters: {e}")
    
    # Test 5: Build complete prompt
    print("\n[Test 5] Build Complete Prompt")
    try:
        sample_metadata = {"total_optimization_cycles": 0, "sample_size": 1}
        prompt = prompt_manager.build_prompt(
            sample_annotations, sample_logs, sample_parameters, sample_metadata
        )
        print(f"  ✓ Complete prompt built ({len(prompt)} characters)")
        print(f"  Contains SYSTEM CONTEXT: {'SYSTEM CONTEXT' in prompt}")
        print(f"  Contains OUTPUT FORMAT: {'OUTPUT FORMAT REQUIREMENTS' in prompt}")
        print(f"  Preview (first 200 chars):")
        print(f"  {prompt[:200]}...")
    except Exception as e:
        print(f"  ✗ Error building prompt: {e}")
        import traceback
        traceback.print_exc()
    
    print("\n" + "=" * 60)
    print("All tests completed!")
    print("Note: This module generates prompts for LLM-based optimization analysis.")
    print("=" * 60)


if __name__ == "__main__":
    main()

