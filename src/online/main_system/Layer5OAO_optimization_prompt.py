"""
Layer 5 OAO - Optimization Analysis Prompt Module

This module provides a professionally designed prompt for LLM-based optimization analysis.
The prompt follows prompt engineering best practices:
- Clear role definition
- Structured task breakdown
- Quantified evaluation criteria
- Explicit output format requirements
- Context-aware reasoning guidance
"""

from typing import Dict, Any, List, Optional
from pathlib import Path
import json
from datetime import datetime


class OptimizationPrompt:
    """
    Professional prompt for LLM-based parameter optimization analysis.
    
    This prompt is designed to analyze expert annotations and system logs,
    identify optimization opportunities, and provide actionable recommendations.
    """
    
    def __init__(self):
        """Initialize the optimization prompt manager."""
        self.prompt_version = "1.0"
        self.prompt_date = "2025-12-09"
    
    def build_prompt(
        self,
        expert_annotations: List[Dict[str, Any]],
        system_logs: List[Dict[str, Any]],
        current_parameters: Dict[str, Any],
        optimization_metadata: Dict[str, Any]
    ) -> str:
        """
        Build the complete optimization analysis prompt.
        
        Args:
            expert_annotations: List of expert annotation records
            system_logs: List of corresponding system log records
            current_parameters: Current parameter values from optimization_parameters.json
            optimization_metadata: Metadata about optimization cycle
            
        Returns:
            Complete prompt string for LLM analysis
        """
        
        # Format expert annotations and system logs
        annotations_summary = self._format_annotations_summary(expert_annotations)
        logs_summary = self._format_logs_summary(system_logs)
        parameters_summary = self._format_parameters_summary(current_parameters)
        
        prompt = f"""You are an expert system optimization analyst specializing in human-robot collaborative assembly systems. Your task is to analyze system performance data and expert annotations to identify parameter optimization opportunities.

{'='*80}
SYSTEM CONTEXT
{'='*80}

This is a multi-layer assembly system with three main optimization domains:
1. DECISION LAYER: Semantic diagnosis using LLM-based frame comparison (PASS/FAIL decisions)
2. VISION LAYER: VLM-based coarse localization for target component identification
3. EXECUTION LAYER: Robot motion control parameters (MoveJ path planning and execution)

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
   - Parameter name: [full parameter path, e.g., "decision.score_threshold"]
   - Current value: [exact current value]
   - Recommended value: [specific recommended value]
   - Adjustment direction: [Increase/Decrease/Change]
   - Adjustment magnitude: [small: <10%, medium: 10-25%, large: >25%]
   - Reasoning: [clear explanation linking data patterns to parameter change]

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
      "parameter_name": "decision.score_threshold",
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
        """Format expert annotations into a readable summary."""
        if not annotations:
            return "No expert annotations available."
        
        summary_lines = [
            f"Total annotated tasks: {len(annotations)}",
            "",
            "Task-level statistics:"
        ]
        
        # Aggregate statistics
        decision_stats = {
            "total": 0,
            "pass_count": 0,
            "fail_count": 0,
            "good_quality_count": 0,
            "defect_count": 0,
            "false_positive": 0,
            "false_negative": 0
        }
        
        vision_stats = {
            "total": 0,
            "success_count": 0,
            "failure_count": 0
        }
        
        execution_stats = {
            "total": 0,
            "avg_time": 0.0,
            "safety_incidents": 0
        }
        
        for ann in annotations:
            # Decision layer stats
            if "decision_result" in ann:
                decision_stats["total"] += 1
                if ann["decision_result"] == "PASS":
                    decision_stats["pass_count"] += 1
                else:
                    decision_stats["fail_count"] += 1
                
                if "final_quality" in ann:
                    if ann["final_quality"] == "GOOD":
                        decision_stats["good_quality_count"] += 1
                        if ann["decision_result"] == "FAIL":
                            decision_stats["false_negative"] += 1
                    else:
                        decision_stats["defect_count"] += 1
                        if ann["decision_result"] == "PASS":
                            decision_stats["false_positive"] += 1
            
            # Vision layer stats
            if "localization_success" in ann:
                vision_stats["total"] += 1
                if ann["localization_success"]:
                    vision_stats["success_count"] += 1
                else:
                    vision_stats["failure_count"] += 1
            
            # Execution layer stats
            if "execution_time_seconds" in ann:
                execution_stats["total"] += 1
                execution_stats["avg_time"] += ann["execution_time_seconds"]
                if ann.get("safety_incident", False):
                    execution_stats["safety_incidents"] += 1
        
        if decision_stats["total"] > 0:
            summary_lines.extend([
                f"  Decision Layer:",
                f"    Total tasks: {decision_stats['total']}",
                f"    PASS: {decision_stats['pass_count']}, FAIL: {decision_stats['fail_count']}",
                f"    Final quality - GOOD: {decision_stats['good_quality_count']}, DEFECT: {decision_stats['defect_count']}",
                f"    False Positive (PASS but DEFECT): {decision_stats['false_positive']}",
                f"    False Negative (FAIL but GOOD): {decision_stats['false_negative']}",
                f"    Accuracy: {(decision_stats['good_quality_count'] + decision_stats['defect_count'] - decision_stats['false_positive'] - decision_stats['false_negative']) / max(decision_stats['total'], 1) * 100:.1f}%",
                ""
            ])
        
        if vision_stats["total"] > 0:
            summary_lines.extend([
                f"  Vision Layer:",
                f"    Total localization attempts: {vision_stats['total']}",
                f"    Success: {vision_stats['success_count']}, Failure: {vision_stats['failure_count']}",
                f"    Success rate: {vision_stats['success_count'] / max(vision_stats['total'], 1) * 100:.1f}%",
                ""
            ])
        
        if execution_stats["total"] > 0:
            avg_time = execution_stats["avg_time"] / max(execution_stats["total"], 1)
            summary_lines.extend([
                f"  Execution Layer:",
                f"    Total executions: {execution_stats['total']}",
                f"    Average execution time: {avg_time:.2f} seconds",
                f"    Safety incidents: {execution_stats['safety_incidents']}",
                ""
            ])
        
        # Add sample task details (first 3)
        summary_lines.append("Sample task details (first 3):")
        for i, ann in enumerate(annotations[:3]):
            summary_lines.append(f"  Task {i+1}: {json.dumps(ann, indent=4, ensure_ascii=False)}")
        
        return "\n".join(summary_lines)
    
    def _format_logs_summary(self, logs: List[Dict[str, Any]]) -> str:
        """Format system logs into a readable summary."""
        if not logs:
            return "No system logs available."
        
        summary_lines = [
            f"Total log entries: {len(logs)}",
            "",
            "System performance metrics:"
        ]
        
        # Aggregate metrics
        metrics = {
            "decision_avg_scores": {"safety": [], "spatial": [], "operation": [], "overall": []},
            "vision_avg_confidence": [],
            "vision_avg_time": [],
            "execution_avg_time": [],
            "execution_max_current": []
        }
        
        for log in logs:
            if "decision_scores" in log:
                for key in metrics["decision_avg_scores"]:
                    if key in log["decision_scores"]:
                        metrics["decision_avg_scores"][key].append(log["decision_scores"][key])
            
            if "localization_confidence" in log:
                metrics["vision_avg_confidence"].append(log["localization_confidence"])
            if "localization_time_seconds" in log:
                metrics["vision_avg_time"].append(log["localization_time_seconds"])
            
            if "execution_time_seconds" in log:
                metrics["execution_avg_time"].append(log["execution_time_seconds"])
            if "max_joint_current" in log:
                metrics["execution_max_current"].append(log["max_joint_current"])
        
        # Format aggregated metrics
        if metrics["decision_avg_scores"]["overall"]:
            summary_lines.append("  Decision Layer:")
            for key, values in metrics["decision_avg_scores"].items():
                if values:
                    avg = sum(values) / len(values)
                    summary_lines.append(f"    Average {key}_score: {avg:.2f}")
        
        if metrics["vision_avg_confidence"]:
            avg_conf = sum(metrics["vision_avg_confidence"]) / len(metrics["vision_avg_confidence"])
            summary_lines.append(f"  Vision Layer - Average confidence: {avg_conf:.2f}")
        
        if metrics["vision_avg_time"]:
            avg_time = sum(metrics["vision_avg_time"]) / len(metrics["vision_avg_time"])
            summary_lines.append(f"  Vision Layer - Average localization time: {avg_time:.2f}s")
        
        if metrics["execution_avg_time"]:
            avg_time = sum(metrics["execution_avg_time"]) / len(metrics["execution_avg_time"])
            summary_lines.append(f"  Execution Layer - Average execution time: {avg_time:.2f}s")
        
        if metrics["execution_max_current"]:
            max_curr = max(metrics["execution_max_current"])
            summary_lines.append(f"  Execution Layer - Peak joint current: {max_curr:.2f}A")
        
        return "\n".join(summary_lines)
    
    def _format_parameters_summary(self, parameters: Dict[str, Any]) -> str:
        """Format current parameters into a readable summary."""
        summary_lines = []
        
        for layer_name, layer_data in parameters.items():
            if layer_name == "optimization_metadata" or layer_name == "version" or layer_name == "last_updated" or layer_name == "description":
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
    """Test function for OptimizationPrompt module."""
    print("=" * 60)
    print("Testing OptimizationPrompt Module")
    print("=" * 60)
    
    prompt_manager = OptimizationPrompt()
    print(f"\n✓ OptimizationPrompt initialized")
    print(f"  Version: {prompt_manager.prompt_version}")
    
    # Test with sample data
    sample_annotations = [
        {
            "task_id": "task_001",
            "decision_result": "PASS",
            "final_quality": "GOOD",
            "localization_success": True,
            "execution_time_seconds": 12.5
        }
    ]
    
    sample_logs = [
        {
            "task_id": "task_001",
            "decision_scores": {"safety": 85, "spatial": 80, "operation": 90, "overall": 85},
            "localization_confidence": 0.85,
            "execution_time_seconds": 12.5
        }
    ]
    
    sample_parameters = {
        "decision_layer": {
            "parameters": {
                "score_threshold": {
                    "parameter_name": "decision.score_threshold",
                    "current_default": 70.0
                }
            }
        }
    }
    
    sample_metadata = {"total_optimization_cycles": 0}
    
    prompt = prompt_manager.build_prompt(
        sample_annotations,
        sample_logs,
        sample_parameters,
        sample_metadata
    )
    
    print(f"\n✓ Prompt built (length: {len(prompt)} characters)")
    print(f"\nPreview (first 500 chars):")
    print(prompt[:500] + "...")
    
    print("\n" + "=" * 60)
    print("Test completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()

