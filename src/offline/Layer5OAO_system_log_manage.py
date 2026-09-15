"""
System Log Management Script
Converts system log txt files to structured JSON format
Generates expert annotation files using GPT model
"""

import os
import json
import re
import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional
import ast

# Add parent directory to path for importing infra modules
sys.path.insert(0, str(Path(__file__).parent.parent / "online" / "main_system"))

try:
    from infra_llm_client import get_llm_client
except ImportError:
    print("Warning: Could not import infra_llm_client. GPT annotation generation will not work.")
    get_llm_client = None


class SystemLogParser:
    """Parser for system log files"""
    
    def __init__(self):
        self.log_entries = []
        self.structured_data = {}
        self.service_logs = {}
        self.timestamp_logs = []
        
    def parse_file(self, file_path: str) -> Dict[str, Any]:
        """Parse a single log file and return structured data"""
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        lines = content.split('\n')
        file_name = os.path.basename(file_path)
        
        # Extract timestamp from filename (format: YYYYMMDD_HHMMSS_system_log.txt)
        timestamp_match = re.match(r'(\d{8}_\d{6})_system_log\.txt', file_name)
        log_timestamp = timestamp_match.group(1) if timestamp_match else None
        
        result = {
            "file_metadata": {
                "filename": file_name,
                "log_timestamp": log_timestamp,
                "total_lines": len(lines),
                "file_size_bytes": os.path.getsize(file_path)
            },
            "system_info": {},
            "service_logs": {},
            "timestamp_logs": [],
            "structured_data": {},
            "raw_sections": []
        }
        
        current_section = []
        current_service = None
        in_structured_block = False
        structured_block = []
        
        for i, line in enumerate(lines):
            # System initialization
            if "System logging setup complete" in line:
                result["system_info"]["initialization"] = line.strip()
            
            # Service layer logs (format: [ServiceName] message)
            service_match = re.match(r'\[([^\]]+)\]\s*(.*)', line)
            if service_match:
                service_name = service_match.group(1)
                message = service_match.group(2).strip()
                
                if service_name not in result["service_logs"]:
                    result["service_logs"][service_name] = []
                
                result["service_logs"][service_name].append({
                    "line_number": i + 1,
                    "message": message,
                    "raw_line": line.strip()
                })
                current_service = service_name
                continue
            
            # Timestamp logs (format: YYYY-MM-DD HH:MM:SS - module - LEVEL - message)
            timestamp_match = re.match(
                r'(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})\s+-\s+([^-]+)\s+-\s+(\w+)\s+-\s+(.*)',
                line
            )
            if timestamp_match:
                timestamp = timestamp_match.group(1)
                module = timestamp_match.group(2).strip()
                level = timestamp_match.group(3)
                message = timestamp_match.group(4).strip()
                
                result["timestamp_logs"].append({
                    "line_number": i + 1,
                    "timestamp": timestamp,
                    "module": module,
                    "level": level,
                    "message": message,
                    "raw_line": line.strip()
                })
                continue
            
            # Structured data blocks (Python dict format)
            if line.strip().startswith('{') or (line.strip() and in_structured_block):
                in_structured_block = True
                structured_block.append(line)
                
                # Try to parse when we see closing brace
                if line.strip().endswith('}'):
                    try:
                        block_text = '\n'.join(structured_block)
                        # Try to evaluate as Python dict
                        parsed = ast.literal_eval(block_text)
                        if isinstance(parsed, dict):
                            result["structured_data"][f"block_{len(result['structured_data'])}"] = {
                                "line_start": i - len(structured_block) + 1,
                                "line_end": i + 1,
                                "data": parsed
                            }
                            structured_block = []
                            in_structured_block = False
                    except:
                        # If parsing fails, keep collecting
                        pass
                continue
            else:
                if in_structured_block and not line.strip():
                    # Empty line might end a block
                    try:
                        block_text = '\n'.join(structured_block)
                        parsed = ast.literal_eval(block_text)
                        if isinstance(parsed, dict):
                            result["structured_data"][f"block_{len(result['structured_data'])}"] = {
                                "line_start": i - len(structured_block),
                                "line_end": i,
                                "data": parsed
                            }
                    except:
                        pass
                    structured_block = []
                    in_structured_block = False
            
            # Section markers (lines with === or ---)
            if re.match(r'^[=]{3,}', line) or re.match(r'^[-]{3,}', line):
                if current_section:
                    result["raw_sections"].append({
                        "marker": current_section[0] if current_section else "",
                        "content": '\n'.join(current_section[1:]) if len(current_section) > 1 else "",
                        "line_start": i - len(current_section),
                        "line_end": i
                    })
                current_section = [line.strip()]
            elif current_section:
                current_section.append(line)
        
        # Extract special sections
        result.update(self._extract_special_sections(content))
        
        # Statistics
        result["statistics"] = {
            "total_service_logs": sum(len(logs) for logs in result["service_logs"].values()),
            "total_timestamp_logs": len(result["timestamp_logs"]),
            "total_structured_blocks": len(result["structured_data"]),
            "services_found": list(result["service_logs"].keys())
        }
        
        return result
    
    def _extract_special_sections(self, content: str) -> Dict[str, Any]:
        """Extract special sections like diagnosis results, frame selection, etc."""
        special_sections = {}
        
        # Diagnosis Result section
        diagnosis_match = re.search(
            r'\[Layer2STD Service\] Diagnosis Result:.*?Decision:\s*(\w+).*?Reason:\s*(.*?)(?=Scores:|$)',
            content,
            re.DOTALL
        )
        if diagnosis_match:
            special_sections["diagnosis_result"] = {
                "decision": diagnosis_match.group(1).strip(),
                "reason": diagnosis_match.group(2).strip()
            }
            
            # Extract scores
            scores_match = re.search(
                r'Scores:\s*Safety:\s*([\d.]+).*?Spatial:\s*([\d.]+).*?Operation:\s*([\d.]+).*?Overall:\s*([\d.]+)',
                content,
                re.DOTALL
            )
            if scores_match:
                special_sections["diagnosis_result"]["scores"] = {
                    "safety": float(scores_match.group(1)),
                    "spatial": float(scores_match.group(2)),
                    "operation": float(scores_match.group(3)),
                    "overall": float(scores_match.group(4))
                }
            
            # Extract differences
            diff_match = re.search(
                r'Differences:\s*Critical:\s*(\d+).*?Major:\s*(\d+).*?Minor:\s*(\d+).*?Negligible:\s*(\d+)',
                content,
                re.DOTALL
            )
            if diff_match:
                special_sections["diagnosis_result"]["differences"] = {
                    "critical": int(diff_match.group(1)),
                    "major": int(diff_match.group(2)),
                    "minor": int(diff_match.group(3)),
                    "negligible": int(diff_match.group(4))
                }
            
            # Extract summary
            summary_match = re.search(r'Summary:\s*(.*?)(?=\n===|\n---|$)', content, re.DOTALL)
            if summary_match:
                special_sections["diagnosis_result"]["summary"] = summary_match.group(1).strip()
        
        # Frame Selection Result
        frame_match = re.search(
            r'\[Layer2STD Service\] Frame Selection Result:.*?Selected Frame:\s*([^\n]+).*?Camera Side:\s*(\w+).*?Frame Index:\s*(\d+).*?Confidence Score:\s*([\d.]+)',
            content,
            re.DOTALL
        )
        if frame_match:
            special_sections["frame_selection"] = {
                "selected_frame": frame_match.group(1).strip(),
                "camera_side": frame_match.group(2).strip(),
                "frame_index": int(frame_match.group(3)),
                "confidence_score": float(frame_match.group(4))
            }
        
        # Localization results
        loc_match = re.search(
            r'✓ Localization completed:\s*(\d+)\s*point\(s\)\s*found',
            content
        )
        if loc_match:
            special_sections["localization"] = {
                "points_found": int(loc_match.group(1))
            }
            
            # Extract 3D coordinates
            coord_matches = re.findall(
                r'✓\s*3D coordinate:\s*X=([\d.-]+)\s*mm,\s*Y=([\d.-]+)\s*mm,\s*Z=([\d.-]+)\s*mm',
                content
            )
            if coord_matches:
                special_sections["localization"]["coordinates"] = [
                    {"x": float(x), "y": float(y), "z": float(z)}
                    for x, y, z in coord_matches
                ]
        
        # Workflow summary
        workflow_match = re.search(
            r'Workflow Summary:.*?Image:\s*([^\n]+).*?Localization points:\s*(\d+).*?3D coordinates:\s*(\d+)',
            content,
            re.DOTALL
        )
        if workflow_match:
            special_sections["workflow_summary"] = {
                "image": workflow_match.group(1).strip(),
                "localization_points": int(workflow_match.group(2)),
                "3d_coordinates": int(workflow_match.group(3))
            }
        
        return special_sections


def convert_logs_to_json(input_dir: str, output_dir: str):
    """Convert all log files in input_dir to JSON format and save to output_dir"""
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    # Create output directory if it doesn't exist
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Find all txt files
    log_files = sorted(input_path.glob("*.txt"))
    
    if not log_files:
        print(f"No .txt files found in {input_dir}")
        return
    
    print(f"Found {len(log_files)} log files to process")
    
    parser = SystemLogParser()
    processed_count = 0
    
    for log_file in log_files:
        try:
            print(f"Processing: {log_file.name}")
            
            # Parse the log file
            parsed_data = parser.parse_file(str(log_file))
            
            # Create output filename
            output_filename = log_file.stem + ".json"
            output_file = output_path / output_filename
            
            # Save as JSON with indentation
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(parsed_data, f, indent=2, ensure_ascii=False)
            
            processed_count += 1
            print(f"  ✓ Saved to: {output_file.name}")
            
        except Exception as e:
            print(f"  ✗ Error processing {log_file.name}: {str(e)}")
            continue
    
    print(f"\nCompleted! Processed {processed_count}/{len(log_files)} files")
    print(f"Output directory: {output_dir}")


def extract_key_info_from_log(log_data: Dict[str, Any]) -> Dict[str, Any]:
    """Extract key information from system log JSON for annotation generation"""
    key_info = {
        "log_timestamp": log_data.get("file_metadata", {}).get("log_timestamp", ""),
        "diagnosis_result": log_data.get("diagnosis_result", {}),
        "frame_selection": log_data.get("frame_selection", {}),
        "localization": log_data.get("localization", {}),
        "workflow_summary": log_data.get("workflow_summary", {}),
        "task_data": None,
        "execution_info": {},
        "service_messages": []
    }
    
    # Extract task data from structured_data
    structured_data = log_data.get("structured_data", {})
    for block_key, block_data in structured_data.items():
        block_content = block_data.get("data", {})
        if isinstance(block_content, dict):
            # Look for task-related data
            if "task_num" in block_content or "TaskID" in block_content.get("data_by_header", {}):
                key_info["task_data"] = block_content
                break
    
    # Extract service messages for context
    service_logs = log_data.get("service_logs", {})
    for service_name, logs in service_logs.items():
        for log_entry in logs[:5]:  # Take first 5 messages per service
            key_info["service_messages"].append({
                "service": service_name,
                "message": log_entry.get("message", "")
            })
    
    # Extract execution time and other execution info from service logs
    timestamp_logs = log_data.get("timestamp_logs", [])
    
    # Look for execution-related messages
    for log_entry in timestamp_logs:
        message = log_entry.get("message", "")
        if "execution" in message.lower() or "movej" in message.lower() or "path_planning" in message.lower():
            key_info["execution_info"]["messages"] = key_info["execution_info"].get("messages", [])
            key_info["execution_info"]["messages"].append(message)
    
    # Extract task type from service messages
    for msg in key_info["service_messages"]:
        message_text = msg.get("message", "")
        if "Engine" in message_text:
            key_info["task_type"] = "Engine"
            break
        elif "Pump" in message_text:
            key_info["task_type"] = "Pump"
            break
    
    return key_info


def build_annotation_prompt(key_info: Dict[str, Any], template: Dict[str, Any]) -> str:
    """Build prompt for GPT to generate expert annotation"""
    
    # Extract information
    log_timestamp = key_info.get("log_timestamp", "")
    diagnosis = key_info.get("diagnosis_result", {})
    frame_selection = key_info.get("frame_selection", {})
    localization = key_info.get("localization", {})
    task_data = key_info.get("task_data", {})
    
    # Build prompt
    prompt = f"""You are an expert annotator analyzing a robotic assembly system log. Based on the following system log data, generate a professional expert annotation following the provided template.

System Log Information:
- Log Timestamp: {log_timestamp}

Decision Layer (Layer2STD) Information:
"""
    
    if diagnosis:
        prompt += f"""- System Decision: {diagnosis.get('decision', 'N/A')}
- Reason: {diagnosis.get('reason', 'N/A')}
- Scores: Safety={diagnosis.get('scores', {}).get('safety', 0)}, Spatial={diagnosis.get('scores', {}).get('spatial', 0)}, Operation={diagnosis.get('scores', {}).get('operation', 0)}, Overall={diagnosis.get('scores', {}).get('overall', 0)}
- Differences: Critical={diagnosis.get('differences', {}).get('critical', 0)}, Major={diagnosis.get('differences', {}).get('major', 0)}, Minor={diagnosis.get('differences', {}).get('minor', 0)}, Negligible={diagnosis.get('differences', {}).get('negligible', 0)}
- Summary: {diagnosis.get('summary', 'N/A')}
"""
    else:
        prompt += "- No diagnosis result available (system may not have completed diagnosis)\n"
    
    prompt += f"""
Vision Layer (Layer3SVA) Information:
"""
    
    if frame_selection:
        prompt += f"""- Selected Frame: {frame_selection.get('selected_frame', 'N/A')}
- Camera Side: {frame_selection.get('camera_side', 'N/A')}
- Confidence Score: {frame_selection.get('confidence_score', 0)}
"""
    else:
        prompt += "- No frame selection result available\n"
    
    if localization:
        prompt += f"""- Localization Points Found: {localization.get('points_found', 0)}
- Coordinates: {localization.get('coordinates', [])}
"""
    else:
        prompt += "- No localization result available\n"
    
    prompt += f"""
Task Information:
"""
    
    if task_data:
        task_info = task_data.get("data_by_header", {})
        case = task_data.get("case", "Unknown")
        task_num = task_data.get("task_num", task_data.get("TaskID", "N/A"))
        
        if task_info:
            prompt += f"""- Case: {case}
- Task ID: {task_info.get('TaskID', task_num)}
- Task Description: {task_info.get('TaskDescription', 'N/A')}
- Task Type: {case.lower()}_assembly (infer from case name)
- Success Criteria: {task_info.get('Success Criteria', 'N/A')}
- Failure Indicators: {task_info.get('Failure Indicators', 'N/A')}
"""
        else:
            prompt += f"""- Case: {case}
- Task Data: {json.dumps(task_data, indent=2, ensure_ascii=False)[:500]}
"""
    else:
        # Try to infer from service messages
        task_type = key_info.get("task_type", "unknown")
        prompt += f"""- Task Type: {task_type}_assembly (inferred from logs)
- No detailed task data available in structured format
"""
    
    prompt += f"""
Template Structure:
{json.dumps(template, indent=2)}

Instructions:
1. Fill in all required fields based on the system log data provided above
2. For decision_layer_annotation:
   - system_decision: Use the decision from diagnosis_result (PASS/FAIL)
   - final_quality: Infer based on scores and differences (PASS/DEFECT)
   - error_type: Determine if false_positive, false_negative, or correct
   - dimension_analysis: Set flags based on which dimensions have issues (safety/spatial/operation)
   - expert_notes: Write 1-2 sentences summarizing the decision layer performance

3. For vision_layer_annotation:
   - localization_success: true if points_found > 0, false otherwise
   - failure_stage: "none" if successful, otherwise describe where it failed (e.g., "frame_selection", "localization", "coordinate_conversion")
   - part_type: Extract from task description (e.g., "orange plastic shaft seal", "pump flange", "mesh inlet cover") or use "unknown"
   - viewpoint: Use camera_side from frame_selection (e.g., "right", "left", "top") or "unknown" if not available
   - lighting_condition: "normal" (default, as not specified in logs)
   - expert_notes: Write 1-2 sentences about vision layer performance, mention confidence scores if available

4. For execution_layer_annotation:
   - execution_time_seconds: Estimate based on log timestamp range or use reasonable default (10-20 seconds)
   - safety_incident: false (default, as no incidents mentioned)
   - subjective_comfort_rating: Rate 1-5 based on system performance (default 3-4)
   - motion_smoothness_rating: Rate 1-5 based on system performance (default 3-4)
   - expert_notes: Write 1-2 sentences about execution layer performance

5. Generate realistic and professional annotations. Use the log_timestamp to create task_id and timestamp fields.
6. For task_type field: Use format like "engine_assembly", "pump_flange_assembly", etc. based on the case name.
7. For expert_id and operator_id: Use format like "expert_001", "operator_A" (use consistent but varied IDs).
8. Be specific and accurate based on the actual log data provided. If information is missing, indicate uncertainty but still provide reasonable defaults.

Return ONLY valid JSON following the template structure, no additional text or markdown formatting. Ensure all boolean and numeric fields match the template types exactly.
"""
    
    return prompt


def generate_expert_annotation(log_json_path: str, template_path: str, output_path: str) -> bool:
    """Generate expert annotation file using GPT model"""
    
    if not get_llm_client:
        print("Error: LLM client not available. Cannot generate annotations.")
        return False
    
    try:
        # Load system log JSON
        with open(log_json_path, 'r', encoding='utf-8') as f:
            log_data = json.load(f)
        
        # Load template
        with open(template_path, 'r', encoding='utf-8') as f:
            template = json.load(f)
        
        # Extract key information
        key_info = extract_key_info_from_log(log_data)
        
        # Build prompt
        prompt = build_annotation_prompt(key_info, template)
        
        # Call GPT
        print(f"  Calling GPT to generate annotation...")
        llm_client = get_llm_client()
        
        system_prompt = """You are an expert annotator for robotic assembly systems. Generate professional, accurate annotations based on system log data. Return only valid JSON, no markdown or additional text."""
        
        response = llm_client.call_json(prompt, system_prompt=system_prompt)
        
        # Validate and save
        if isinstance(response, dict):
            # Ensure all required fields are present
            annotation = template.copy()
            annotation.update(response)
            
            # Set timestamp from log
            log_timestamp = key_info.get("log_timestamp", "")
            if log_timestamp:
                # Convert YYYYMMDD_HHMMSS to ISO format
                try:
                    dt = datetime.strptime(log_timestamp, "%Y%m%d_%H%M%S")
                    annotation["timestamp"] = dt.strftime("%Y-%m-%dT%H:%M:%SZ")
                    annotation["task_id"] = f"task_{log_timestamp}"
                except:
                    annotation["timestamp"] = ""
                    annotation["task_id"] = f"task_{log_timestamp}"
            
            # Save annotation
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(annotation, f, indent=2, ensure_ascii=False)
            
            return True
        else:
            print(f"  Error: GPT returned invalid response format")
            return False
            
    except Exception as e:
        print(f"  Error generating annotation: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def generate_expert_annotations(
    log_json_dir: str,
    template_path: str,
    output_dir: str,
    num_files: Optional[int] = None
):
    """Generate expert annotation files for system log JSON files"""
    
    log_json_path = Path(log_json_dir)
    output_path = Path(output_dir)
    template_file = Path(template_path)
    
    # Create output directory if it doesn't exist
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Find all JSON log files
    log_files = sorted(log_json_path.glob("*_system_log.json"))
    
    if not log_files:
        print(f"No system log JSON files found in {log_json_dir}")
        return
    
    if num_files:
        log_files = log_files[:num_files]
    
    print(f"Found {len(log_files)} log files to process")
    
    processed_count = 0
    
    for log_file in log_files:
        try:
            print(f"Processing: {log_file.name}")
            
            # Extract timestamp from filename (format: YYYYMMDD_HHMMSS_system_log.json)
            timestamp_match = re.match(r'(\d{8}_\d{6})_system_log\.json', log_file.name)
            if not timestamp_match:
                print(f"  ✗ Skipping: Invalid filename format")
                continue
            
            timestamp = timestamp_match.group(1)
            output_filename = f"{timestamp}_expert_annotation.json"
            output_file = output_path / output_filename
            
            # Generate annotation
            success = generate_expert_annotation(
                str(log_file),
                str(template_file),
                str(output_file)
            )
            
            if success:
                processed_count += 1
                print(f"  ✓ Saved to: {output_file.name}")
            else:
                print(f"  ✗ Failed to generate annotation")
            
        except Exception as e:
            print(f"  ✗ Error processing {log_file.name}: {str(e)}")
            continue
    
    print(f"\nCompleted! Processed {processed_count}/{len(log_files)} files")
    print(f"Output directory: {output_dir}")


if __name__ == "__main__":
    # Define paths
    base_dir = Path(__file__).parent.parent
    input_directory = base_dir / "data" / "Layer5OAO" / "system_log_collection"
    output_directory = base_dir / "data" / "Layer5OAO" / "system_log_collection_json"
    
    # Convert logs (if needed)
    # convert_logs_to_json(str(input_directory), str(output_directory))
    
    # Generate expert annotations (test with 2 files first)
    log_json_directory = base_dir / "data" / "Layer5OAO" / "system_log_collection_json"
    template_file = base_dir / "data" / "Layer5OAO" / "feedback_collection" / "expert_annotation_template.json"
    annotation_output_directory = base_dir / "data" / "Layer5OAO" / "feedback_collection"
    
    print("=" * 60)
    print("Generating Expert Annotations (All files)")
    print("=" * 60)
    generate_expert_annotations(
        str(log_json_directory),
        str(template_file),
        str(annotation_output_directory),
        num_files=None  # Process all files
    )

