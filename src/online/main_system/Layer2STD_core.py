"""
LLM-based semantic diagnosis core: compares current frames with reference frames using Claude/GPT API, applies decision logic, and optionally selects best frame.
"""

import json
import base64
import requests
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any, Union, Tuple
from dataclasses import dataclass, field

_current_dir = Path(__file__).resolve().parent
_parent_dir = _current_dir.parent
if str(_parent_dir) not in sys.path:
    sys.path.insert(0, str(_parent_dir))

try:
    import importlib
    get_config = importlib.import_module('main_system.infra_config').get_config
except ImportError:
    get_config = None

try:
    Logger = importlib.import_module('main_system.infra_log').Logger
except ImportError:
    Logger = None

try:
    DecisionPrompt = importlib.import_module('main_system.Layer2STD_prompt_decision').DecisionPrompt
except ImportError:
    DecisionPrompt = None

try:
    build_frame_selection_prompt = importlib.import_module('main_system.Layer2STD_prompt_selection').build_frame_selection_prompt
except ImportError:
    build_frame_selection_prompt = None


@dataclass
class Difference:
    description: str
    is_problem: bool
    severity: str  # CRITICAL, MAJOR, MINOR, NEGLIGIBLE
    category: str  # safety, spatial, operation


@dataclass
class DiagnosisResult:
    video_name: str
    timestamp: str
    safety_score: float
    spatial_score: float
    operation_score: float
    overall_score: float
    differences: List[Difference] = field(default_factory=list)
    summary: str = ""
    decision: str = ""  # PASS or FAIL
    reason: str = ""
    
    @property
    def critical(self) -> List[Difference]:
        return [d for d in self.differences if d.is_problem and d.severity == 'CRITICAL']
    
    @property
    def major(self) -> List[Difference]:
        return [d for d in self.differences if d.is_problem and d.severity == 'MAJOR']
    
    @property
    def minor(self) -> List[Difference]:
        return [d for d in self.differences if d.is_problem and d.severity == 'MINOR']
    
    @property
    def negligible(self) -> List[Difference]:
        return [d for d in self.differences if not d.is_problem]


@dataclass
class FrameSelectionResult:
    timestamp: str
    assembly_instructions: str
    selected_frame_name: str
    selected_frame_path: str
    camera_side: str  # "left" or "right"
    frame_index: int
    confidence_score: float
    analysis_report: str
    reasoning: str
    alternative_frames: List[Dict[str, Any]] = field(default_factory=list)


class DecisionCore:
    def __init__(self, config=None):
        if config is None and get_config:
            try:
                config = get_config()
            except Exception:
                config = None
        
        self.config = config
        self.logger = Logger(__name__) if Logger else None
        
        self.prompt_manager = None
        if DecisionPrompt:
            try:
                self.prompt_manager = DecisionPrompt(config)
            except Exception as e:
                if self.logger:
                    self.logger.error(f"Failed to initialize DecisionPrompt: {e}")
        
        project_root = Path(__file__).resolve().parent.parent.parent
        
        if self.config:
            self.model = self.config.get("vlm.model", "claude-sonnet-4-5-20250929")
            self.api_key = self.config.get("vlm.api_key", "")
            self.base_url = self.config.get("vlm.base_url", "https://api.anthropic.com/v1")
            self.temperature = 0.0  # Deterministic for diagnosis
            self.max_tokens = self.config.get("vlm.max_tokens", 4096)
            self.timeout = self.config.get("vlm.timeout", 30)
            decision_params = self.config.get("decision", {})
            self.critical_threshold = decision_params.get("critical_threshold", 1)
            self.major_threshold = decision_params.get("major_threshold", 1)
            self.score_threshold = decision_params.get("score_threshold", 85.0)
            self.max_reference_frames = decision_params.get("max_reference_frames", 2)
            
            llm_config = self.config.get("llm", {})
            self.gpt_model = llm_config.get("model", "gpt-4o")
            self.gpt_api_key = llm_config.get("api_key", "")
            self.gpt_base_url = llm_config.get("base_url", "https://api.openai.com/v1")
            self.gpt_temperature = llm_config.get("temperature", 0.7)
            self.gpt_max_tokens = llm_config.get("max_tokens", 4000)
            self.gpt_timeout = llm_config.get("timeout", 30)
        else:
            self.model = "claude-sonnet-4-5-20250929"
            self.api_key = ""
            self.base_url = "https://api.anthropic.com/v1"
            self.temperature = 0.0
            self.max_tokens = 4096
            self.timeout = 30
            self.critical_threshold = 1
            self.major_threshold = 1
            self.score_threshold = 85.0
            self.max_reference_frames = 2
            
            system_json_path = project_root / "data" / "00_configs" / "system.json"
            if system_json_path.exists():
                with open(system_json_path, 'r', encoding='utf-8') as f:
                    llm_config = json.load(f).get("llm", {})
                    self.gpt_model = llm_config.get("model", "gpt-4o")
                    self.gpt_api_key = llm_config.get("api_key", "")
                    self.gpt_base_url = llm_config.get("base_url", "https://api.openai.com/v1")
                    self.gpt_temperature = llm_config.get("temperature", 0.7)
                    self.gpt_max_tokens = llm_config.get("max_tokens", 4000)
                    self.gpt_timeout = llm_config.get("timeout", 30)
            else:
                self.gpt_model = "gpt-4o"
                self.gpt_api_key = ""
                self.gpt_base_url = "https://api.openai.com/v1"
                self.gpt_temperature = 0.7
                self.gpt_max_tokens = 4000
                self.gpt_timeout = 30
        
        self.extracted_frames_path = str(project_root / "data" / "Layer1MMP" / "extracted_frames")
        self.reference_frames_base_path = project_root / "data" / "Layer2STD" / "reference_frames"
        self.diagnosis_results_path = str(project_root / "data" / "Layer2STD" / "diagnosis_results")
        self.frame_selection_output_path = str(project_root / "data" / "Layer2STD" / "frame_selection_results")
        os.makedirs(self.diagnosis_results_path, exist_ok=True)
        os.makedirs(self.frame_selection_output_path, exist_ok=True)
        
        self.ref_frames = None
        self.ref_frames_path = None
        self.current_frames_path = None
    
    def _load_reference_frames(self, task_data: Dict[str, Any]) -> bool:
        case = task_data.get('case', '')
        data_by_header = task_data.get('data_by_header', {})
        
        task_id = None
        for key in data_by_header.keys():
            if key.lower() in ['taskid', 'task_id', 'task id']:
                task_id = str(data_by_header[key]).strip()
                break
        
        if not task_id:
            task_id = task_data.get('data_by_column', {}).get('Column_1', '').strip()
        
        if not case or not task_id:
            if self.logger:
                self.logger.warning(f"Cannot determine reference frames folder: case={case}, task_id={task_id}")
            return False
        
        ref_folder_path = self.reference_frames_base_path / f"{case}_{task_id}"
        self.ref_frames_path = str(ref_folder_path)
        
        if not ref_folder_path.exists():
            if self.logger:
                self.logger.warning(f"Reference frames folder not found: {ref_folder_path}")
            return False
        
        try:
            frame_files = sorted(ref_folder_path.glob("*.jpg")) + \
                         sorted(ref_folder_path.glob("*.jpeg")) + \
                         sorted(ref_folder_path.glob("*.png"))
            
            if not frame_files:
                if self.logger:
                    self.logger.warning(f"No frame images found in: {ref_folder_path}")
                return False
            
            # Limit to key action frames only
            if len(frame_files) > self.max_reference_frames:
                frame_files = frame_files[:self.max_reference_frames]
            
            frames = []
            for frame_file in frame_files:
                try:
                    with open(frame_file, 'rb') as f:
                        b64 = base64.b64encode(f.read()).decode('utf-8')
                    frames.append({'image_base64': b64, 'filename': frame_file.name})
                except Exception as e:
                    if self.logger:
                        self.logger.warning(f"Failed to load reference frame {frame_file}: {e}")
                    continue
            
            self.ref_frames = frames
            return len(self.ref_frames) > 0
            
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to load reference frames: {e}")
            self.ref_frames = None
            return False
    
    def _load_current_frames(self, folder_path: Optional[Union[str, Path]] = None) -> Optional[List[Dict]]:
        try:
            if folder_path is None:
                extracted_frames_dir = Path(self.extracted_frames_path)
                if not extracted_frames_dir.exists():
                    if self.logger:
                        self.logger.warning(f"Extracted frames directory not found: {extracted_frames_dir}")
                    return None
                
                folders = [f for f in extracted_frames_dir.iterdir() 
                          if f.is_dir() and f.name.endswith('_left')]
                if not folders:
                    if self.logger:
                        self.logger.warning("No _left folders found")
                    return None
                
                folders.sort(key=lambda x: x.stat().st_mtime, reverse=True)
                folder_path = folders[0]
            
            folder_path = Path(folder_path)
            self.current_frames_path = str(folder_path)
            
            if not folder_path.exists():
                if self.logger:
                    self.logger.error(f"Frames folder not found: {folder_path}")
                return None
            
            frame_files = sorted(folder_path.glob("frame_*.jpg")) + \
                         sorted(folder_path.glob("frame_*.jpeg")) + \
                         sorted(folder_path.glob("frame_*.png"))
            
            if not frame_files:
                if self.logger:
                    self.logger.warning(f"No frame images found in: {folder_path}")
                return None
            
            frames = []
            for frame_file in frame_files:
                try:
                    with open(frame_file, 'rb') as f:
                        b64 = base64.b64encode(f.read()).decode('utf-8')
                    
                    frame_idx_str = frame_file.stem.replace("frame_", "").replace("_left", "").replace("_right", "")
                    try:
                        frame_idx = int(frame_idx_str)
                    except ValueError:
                        frame_idx = len(frames)
                    
                    frame_name = frame_file.name
                    camera_side = None
                    if "_left" in frame_name.lower():
                        camera_side = "left"
                    elif "_right" in frame_name.lower():
                        camera_side = "right"
                    
                    frames.append({
                        'frame_idx': frame_idx,
                        'image_base64': b64,
                        'frame_name': frame_name,
                        'frame_path': str(frame_file),
                        'camera_side': camera_side
                    })
                except Exception as e:
                    if self.logger:
                        self.logger.warning(f"Failed to load frame {frame_file}: {e}")
                    continue
            
            frames.sort(key=lambda x: x['frame_idx'])
            return frames
            
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to load current frames: {e}")
            return None
    
    def _prepare_content(self, current_frames: List[Dict]) -> List[Dict]:
        if not self.ref_frames or not current_frames:
            if self.logger:
                self.logger.error("Missing frames for content preparation")
            return []
        
        content = []
        content.append({"type": "text", "text": "\n=== REFERENCE (STANDARD OPERATION) ===\n"})
        for i, ref in enumerate(self.ref_frames, 1):
            filename = ref.get('filename', f'Ref-{i}')
            content.append({"type": "text", "text": f"Ref-{i} ({filename}):"})
            content.append({
                "type": "image",
                "source": {"type": "base64", "media_type": "image/jpeg", "data": ref['image_base64']}
            })
        
        content.append({"type": "text", "text": "\n=== CURRENT OPERATION (TO EVALUATE) ===\n"})
        for i, frame in enumerate(current_frames, 1):
            frame_name = frame.get('frame_name', f'Current-{i}')
            camera_side = frame.get('camera_side', 'unknown')
            content.append({"type": "text", "text": f"Current-{i} ({frame_name}, camera: {camera_side}):"})
            content.append({
                "type": "image",
                "source": {"type": "base64", "media_type": "image/jpeg", "data": frame['image_base64']}
            })
        
        return content
    
    def _call_claude_api(self, content: List[Dict], prompt: str) -> Optional[str]:
        if not self.api_key:
            if self.logger:
                self.logger.error("Claude API key not configured")
            return None
        
        try:
            full_content = content + [{"type": "text", "text": prompt}]
            payload = {
                "model": self.model,
                "messages": [{"role": "user", "content": full_content}],
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "system": "You must respond with valid JSON only. Do not include any markdown formatting, code blocks, or additional text. Return only the raw JSON object."
            }
            headers = {
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json"
            }
            
            response = requests.post(f"{self.base_url}/messages", headers=headers, json=payload, timeout=self.timeout)
            response.raise_for_status()
            result = response.json()
            
            if "content" in result and len(result["content"]) > 0:
                return result["content"][0]["text"]
            else:
                if self.logger:
                    self.logger.error("No content in Claude response")
                return None
                
        except Exception as e:
            if self.logger:
                self.logger.error(f"Claude API call failed: {e}")
            return None
    
    def _parse_response(self, text: str) -> Optional[DiagnosisResult]:
        try:
            cleaned_text = text.strip()
            if cleaned_text.startswith("```"):
                first_newline = cleaned_text.find("\n")
                if first_newline != -1:
                    cleaned_text = cleaned_text[first_newline + 1:]
                    fence_idx = cleaned_text.rfind("```")
                    if fence_idx != -1:
                        cleaned_text = cleaned_text[:fence_idx]
                cleaned_text = cleaned_text.strip()
            
            start = cleaned_text.find('{')
            end = cleaned_text.rfind('}') + 1
            if start < 0 or end <= start:
                if self.logger:
                    self.logger.error("No JSON found in response")
                return None
            
            json_text = cleaned_text[start:end]
            
            try:
                data = json.loads(json_text)
            except json.JSONDecodeError:
                # Repair truncated JSON
                open_braces = json_text.count('{')
                close_braces = json_text.count('}')
                if close_braces < open_braces:
                    json_text += '}' * (open_braces - close_braces)
                open_brackets = json_text.count('[')
                close_brackets = json_text.count(']')
                if close_brackets < open_brackets:
                    json_text += ']' * (open_brackets - close_brackets)
                
                try:
                    data = json.loads(json_text)
                except json.JSONDecodeError:
                    if self.logger:
                        self.logger.error("Failed to parse JSON response")
                    return None
            
            differences = []
            for d in data.get('observed_differences', []):
                severity = d.get('severity', 'NEGLIGIBLE').upper()
                is_problem = d.get('is_problem')
                
                # Auto-correct is_problem based on severity
                if is_problem is None:
                    is_problem = severity in ['CRITICAL', 'MAJOR', 'MINOR']
                elif severity in ['CRITICAL', 'MAJOR', 'MINOR'] and not is_problem:
                    is_problem = True
                elif severity == 'NEGLIGIBLE' and is_problem:
                    is_problem = False
                
                differences.append(Difference(
                    description=d.get('description', ''),
                    is_problem=is_problem,
                    severity=severity,
                    category=d.get('category', 'operation')
                ))
            
            return DiagnosisResult(
                video_name="",
                timestamp=datetime.now().isoformat(),
                safety_score=float(data.get('safety_score', 0)),
                spatial_score=float(data.get('spatial_score', 0)),
                operation_score=float(data.get('operation_score', 0)),
                overall_score=float(data.get('overall_score', 0)),
                differences=differences,
                summary=data.get('summary', '')
            )
            
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to parse response: {e}")
            return None
    
    def _save_raw_diagnosis_report(self, raw_response_text: str, prompt: str, task_data: Dict[str, Any], video_name: str = "") -> bool:
        try:
            timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{timestamp_str}_{video_name or 'unknown'}_raw_failed.json"
            filepath = Path(self.diagnosis_results_path) / filename
            
            report_data = {
                "video_name": video_name or "unknown",
                "timestamp": datetime.now().isoformat(),
                "parse_status": "failed",
                "data_sources": {
                    "current_frames_path": self.current_frames_path or "unknown",
                    "reference_frames_path": self.ref_frames_path or "unknown",
                    "task_data": {
                        "case": task_data.get("case", ""),
                        "task_num": task_data.get("task_num", ""),
                        "instruction_text": task_data.get("instruction_text", "")
                    }
                },
                "raw_response_text": raw_response_text,
                "prompt": prompt
            }
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(report_data, f, indent=2, ensure_ascii=False)
            return True
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to save raw diagnosis report: {e}")
            return False
    
    def _make_decision(self, result: DiagnosisResult) -> DiagnosisResult:
        n_critical = len(result.critical)
        n_major = len(result.major)
        safety_critical = [d for d in result.critical if d.category == 'safety']
        safety_major = [d for d in result.major if d.category == 'safety']
        
        # Safety problems trigger immediate FAIL
        if len(safety_critical) >= 1:
            result.decision = "FAIL"
            result.reason = f"Safety CRITICAL problem(s): {len(safety_critical)}"
            return result
        if len(safety_major) >= 1:
            result.decision = "FAIL"
            result.reason = f"Safety MAJOR problem(s): {len(safety_major)}"
            return result
        
        if n_critical >= self.critical_threshold:
            result.decision = "FAIL"
            result.reason = f"Critical problem(s): {n_critical}"
            return result
        if n_major >= self.major_threshold:
            result.decision = "FAIL"
            result.reason = f"Major problems: {n_major}"
            return result
        if result.overall_score < self.score_threshold:
            result.decision = "FAIL"
            result.reason = f"Score: {result.overall_score:.0f} < {self.score_threshold}"
            return result
        
        result.decision = "PASS"
        result.reason = f"Score: {result.overall_score:.0f}, Critical: {n_critical}, Major: {n_major}"
        return result
    
    def _save_diagnosis_report(self, result: DiagnosisResult, prompt: str, task_data: Dict[str, Any]) -> bool:
        try:
            timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{timestamp_str}_{result.video_name or 'unknown'}.json"
            filepath = Path(self.diagnosis_results_path) / filename
            
            def diff_to_dict(diffs):
                return [{"description": d.description, "category": d.category, "severity": d.severity} for d in diffs]
            
            report_data = {
                "video_name": result.video_name,
                "timestamp": result.timestamp,
                "scores": {
                    "safety": result.safety_score,
                    "spatial": result.spatial_score,
                    "operation": result.operation_score,
                    "overall": result.overall_score
                },
                "differences": {
                    "total": len(result.differences),
                    "critical": diff_to_dict(result.critical),
                    "major": diff_to_dict(result.major),
                    "minor": diff_to_dict(result.minor),
                    "negligible": diff_to_dict(result.negligible)
                },
                "decision": {"result": result.decision, "reason": result.reason},
                "summary": result.summary,
                "data_sources": {
                    "current_frames_path": self.current_frames_path or "unknown",
                    "reference_frames_path": self.ref_frames_path or "unknown",
                    "task_data": {
                        "case": task_data.get("case", ""),
                        "task_num": task_data.get("task_num", ""),
                        "instruction_text": task_data.get("instruction_text", "")
                    }
                },
                "prompt": prompt
            }
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(report_data, f, indent=2, ensure_ascii=False)
            return True
            
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to save diagnosis report: {e}")
            return False
    
    def diagnose(self, task_data: Dict[str, Any], current_frames_folder: Optional[Union[str, Path]] = None, video_name: str = "") -> Optional[DiagnosisResult]:
        current_frames = self._load_current_frames(current_frames_folder)
        if not current_frames:
            if self.logger:
                self.logger.error("Failed to load current frames")
            return None
        
        if not self._load_reference_frames(task_data):
            if self.logger:
                self.logger.error("Failed to load reference frames")
            return None
        
        if not self.prompt_manager:
            if self.logger:
                self.logger.error("prompt_manager not available")
            return None
        
        prompt = self.prompt_manager.build_prompt(task_data)
        if not prompt:
            if self.logger:
                self.logger.error("Failed to build prompt")
            return None
        
        content = self._prepare_content(current_frames)
        response_text = self._call_claude_api(content, prompt)
        if not response_text:
            if self.logger:
                self.logger.error("Failed to get response from Claude API")
            return None
        
        result = self._parse_response(response_text)
        if not result:
            if self.logger:
                self.logger.error("Failed to parse response")
            self._save_raw_diagnosis_report(response_text, prompt, task_data, video_name)
            return None
        
        result = self._make_decision(result)
        result.video_name = video_name
        result.timestamp = datetime.now().isoformat()
        self._save_diagnosis_report(result, prompt, task_data)
        
        if self.logger:
            self.logger.info(f"Diagnosis completed: {result.decision} - {result.reason}")
        
        return result
    
    def _separate_left_right_frames(self, frames: List[Dict]) -> Tuple[List[Dict], List[Dict]]:
        left_frames = []
        right_frames = []
        
        for frame in frames:
            camera_side = frame.get('camera_side')
            if not camera_side:
                frame_name = frame.get('frame_name', '')
                if '_left' in frame_name.lower():
                    camera_side = 'left'
                elif '_right' in frame_name.lower():
                    camera_side = 'right'
            
            frame_data = {
                'frame_index': frame.get('frame_idx', 0),
                'image_base64': frame['image_base64'],
                'frame_name': frame.get('frame_name', ''),
                'frame_path': frame.get('frame_path', ''),
                'camera_side': camera_side or 'unknown'
            }
            
            if camera_side == 'left':
                left_frames.append(frame_data)
            elif camera_side == 'right':
                right_frames.append(frame_data)
        
        left_frames.sort(key=lambda x: x['frame_index'])
        right_frames.sort(key=lambda x: x['frame_index'])
        return left_frames, right_frames
    
    def _extract_assembly_instructions(self, task_data: Dict[str, Any]) -> str:
        instruction_text = task_data.get('instruction_text', '')
        data_by_header = task_data.get('data_by_header', {})
        
        def get_by_header(possible_names: list) -> str:
            for name in possible_names:
                if name in data_by_header:
                    value = data_by_header[name]
                    if value and str(value).strip():
                        return str(value).strip()
                for key in data_by_header.keys():
                    if key.lower() == name.lower():
                        value = data_by_header[key]
                        if value and str(value).strip():
                            return str(value).strip()
            return ""
        
        task_description = get_by_header(['TaskDescription', 'Task Description', 'Description', 'Task']) or instruction_text or ""
        
        if task_description and instruction_text and task_description != instruction_text:
            return f"{task_description}\n\nAdditional details: {instruction_text}"
        return task_description or instruction_text or "Standard assembly operation"
    
    def _prepare_frame_selection_content(self, curr_left: List[Dict], curr_right: List[Dict], assembly_instructions: str) -> List[Dict]:
        content = [{"type": "text", "text": f"ASSEMBLY INSTRUCTIONS:\n{assembly_instructions}\n\n"}]
        content.append({"type": "text", "text": "\n=== OPERATION FRAMES TO SELECT FROM ===\n"})
        
        if curr_left:
            content.append({"type": "text", "text": "LEFT CAMERA:\n"})
            for i, frame in enumerate(curr_left, 1):
                content.append({"type": "text", "text": f"Left-{i}: {frame['frame_name']}"})
                content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": frame['image_base64']}})
        
        if curr_right:
            content.append({"type": "text", "text": "\nRIGHT CAMERA:\n"})
            for i, frame in enumerate(curr_right, 1):
                content.append({"type": "text", "text": f"Right-{i}: {frame['frame_name']}"})
                content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": frame['image_base64']}})
        
        return content
    
    def _call_frame_selection_api_with_fallback(self, content: List[Dict], prompt: str) -> Optional[str]:
        if self.api_key:
            response_text = self._call_claude_api_for_frame_selection(content, prompt)
            if response_text:
                return response_text
        
        if self.gpt_api_key:
            return self._call_gpt_api_for_frame_selection(content, prompt)
        
        return None
    
    def _call_claude_api_for_frame_selection(self, content: List[Dict], prompt: str) -> Optional[str]:
        try:
            full_content = content + [{"type": "text", "text": prompt}]
            payload = {
                "model": self.model,
                "messages": [{"role": "user", "content": full_content}],
                "max_tokens": 4000,
                "temperature": 0.7,
                "system": "You must respond with valid JSON only. Do not include any markdown formatting, code blocks, or additional text. Return only the raw JSON object."
            }
            headers = {
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json"
            }
            
            response = requests.post(f"{self.base_url}/messages", headers=headers, json=payload, timeout=self.timeout)
            response.raise_for_status()
            result = response.json()
            
            if "content" in result and len(result["content"]) > 0:
                return result["content"][0]["text"]
            return None
                
        except Exception as e:
            if self.logger:
                self.logger.error(f"Claude API call failed for frame selection: {e}")
            return None
    
    def _call_gpt_api_for_frame_selection(self, content: List[Dict], prompt: str) -> Optional[str]:
        try:
            gpt_content = []
            for item in content:
                if item.get("type") == "text":
                    gpt_content.append({"type": "text", "text": item.get("text", "")})
                elif item.get("type") == "image":
                    gpt_content.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{item['source']['data']}"}
                    })
            gpt_content.append({"type": "text", "text": prompt})
            
            payload = {
                "model": self.gpt_model,
                "messages": [
                    {
                        "role": "system",
                        "content": "You must respond with valid JSON only. Do not include any markdown formatting, code blocks, or additional text. Return only the raw JSON object."
                    },
                    {"role": "user", "content": gpt_content}
                ],
                "max_tokens": self.gpt_max_tokens,
                "temperature": 0.7
            }
            headers = {"Authorization": f"Bearer {self.gpt_api_key}", "Content-Type": "application/json"}
            
            response = requests.post(f"{self.gpt_base_url}/chat/completions", headers=headers, json=payload, timeout=self.gpt_timeout)
            response.raise_for_status()
            result = response.json()
            
            if "choices" in result and len(result["choices"]) > 0:
                return result["choices"][0]["message"]["content"]
            return None
                
        except Exception as e:
            if self.logger:
                self.logger.error(f"GPT API call failed for frame selection: {e}")
            return None
    
    def _parse_frame_selection_response(self, text: str, assembly_instructions: str, curr_left: List[Dict], curr_right: List[Dict]) -> Optional[FrameSelectionResult]:
        try:
            cleaned_text = text
            if "```json" in text:
                start_marker = text.find("```json") + 7
                end_marker = text.find("```", start_marker)
                if end_marker > start_marker:
                    cleaned_text = text[start_marker:end_marker].strip()
            elif "```" in text:
                start_marker = text.find("```") + 3
                end_marker = text.find("```", start_marker)
                if end_marker > start_marker:
                    cleaned_text = text[start_marker:end_marker].strip()
            
            start = cleaned_text.find('{')
            end = cleaned_text.rfind('}') + 1
            if start < 0 or end <= start:
                if self.logger:
                    self.logger.error("No JSON found in frame selection response")
                return None
            
            json_text = cleaned_text[start:end]
            
            try:
                data = json.loads(json_text)
            except json.JSONDecodeError:
                # Repair truncated JSON
                if json_text.count('{') > json_text.count('}'):
                    missing_braces = json_text.count('{') - json_text.count('}')
                    if '"alternative_frames"' in json_text and json_text.count('[') > json_text.count(']'):
                        json_text += ']'
                    json_text += '}' * missing_braces
                
                try:
                    data = json.loads(json_text)
                except json.JSONDecodeError:
                    if self.logger:
                        self.logger.error("Failed to parse JSON for frame selection")
                    return None
            
            selected_frame_name = data.get('selected_frame_name', '')
            camera_side = data.get('camera_side', '').lower()
            all_frames = curr_left + curr_right
            
            selected_frame_data = None
            for frame in all_frames:
                if frame['frame_name'] == selected_frame_name:
                    selected_frame_data = frame
                    break
            
            if not selected_frame_data:
                frame_index = data.get('frame_index', -1)
                for frame in all_frames:
                    if frame['camera_side'] == camera_side and frame['frame_index'] == frame_index:
                        selected_frame_data = frame
                        selected_frame_name = frame['frame_name']
                        break
            
            if not selected_frame_data:
                if self.logger:
                    self.logger.error("Could not find selected frame in loaded frames")
                return None
            
            return FrameSelectionResult(
                timestamp=datetime.now().isoformat(),
                assembly_instructions=assembly_instructions,
                selected_frame_name=selected_frame_name,
                selected_frame_path=selected_frame_data['frame_path'],
                camera_side=camera_side,
                frame_index=data.get('frame_index', selected_frame_data['frame_index']),
                confidence_score=float(data.get('confidence_score', 0.0)),
                analysis_report=data.get('analysis_report', ''),
                reasoning=data.get('reasoning', ''),
                alternative_frames=data.get('alternative_frames', [])
            )
            
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to parse frame selection response: {e}")
            return None
    
    def _save_frame_selection_result(self, result: FrameSelectionResult) -> str:
        try:
            import shutil
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_dir = Path(self.frame_selection_output_path) / f"{timestamp}_frame_selection"
            os.makedirs(output_dir, exist_ok=True)
            
            selected_frame_src = Path(result.selected_frame_path)
            selected_frame_dst = None
            if selected_frame_src.exists():
                selected_frame_dst = output_dir / result.selected_frame_name
                shutil.copy2(selected_frame_src, selected_frame_dst)
                result.selected_frame_path = str(selected_frame_dst)
            
            result_dict = {
                'timestamp': result.timestamp,
                'assembly_instructions': result.assembly_instructions,
                'selected_frame': {
                    'frame_name': result.selected_frame_name,
                    'frame_path': str(selected_frame_dst) if selected_frame_dst else result.selected_frame_path,
                    'camera_side': result.camera_side,
                    'frame_index': result.frame_index,
                    'confidence_score': result.confidence_score
                },
                'reasoning': result.reasoning,
                'analysis_report': result.analysis_report,
                'alternative_frames': result.alternative_frames
            }
            
            json_path = output_dir / "frame_selection_result.json"
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(result_dict, f, indent=2, ensure_ascii=False)
            
            return str(output_dir)
            
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to save frame selection result: {e}")
            return ""
    
    def select_best_frame(self, task_data: Dict[str, Any], current_frames: Optional[List[Dict]] = None) -> Optional[FrameSelectionResult]:
        if not self.api_key and not self.gpt_api_key:
            if self.logger:
                self.logger.error("Neither Claude nor GPT API key configured for frame selection")
            return None
        
        if not build_frame_selection_prompt:
            if self.logger:
                self.logger.error("Failed to import build_frame_selection_prompt")
            return None
        
        if current_frames is None:
            current_frames = self._load_current_frames()
            if not current_frames:
                if self.logger:
                    self.logger.error("No current frames available for frame selection")
                return None
        
        curr_left, curr_right = self._separate_left_right_frames(current_frames)
        if not curr_left and not curr_right:
            if self.logger:
                self.logger.error("No left or right frames found for frame selection")
            return None
        
        assembly_instructions = self._extract_assembly_instructions(task_data)
        content = self._prepare_frame_selection_content(curr_left, curr_right, assembly_instructions)
        prompt = build_frame_selection_prompt(assembly_instructions)
        response_text = self._call_frame_selection_api_with_fallback(content, prompt)
        
        if not response_text:
            return None
        
        result = self._parse_frame_selection_response(response_text, assembly_instructions, curr_left, curr_right)
        if result:
            self._save_frame_selection_result(result)
        
        return result


def main():
    """
    Simple test workflow for Layer2STD_core.
    Tests the diagnosis and frame selection functionality.
    """
    print("=" * 60)
    print("Layer2STD Core - Test Workflow")
    print("=" * 60)
    
    # Initialize DecisionCore
    print("\n[1] Initializing DecisionCore...")
    try:
        core = DecisionCore()
        print("✓ DecisionCore initialized successfully")
    except Exception as e:
        print(f"✗ Failed to initialize DecisionCore: {e}")
        return
    
    # Prepare test task_data
    # Note: Adjust these values based on your actual test data
    print("\n[2] Preparing test task data...")
    task_data = {
        "case": "Pump",  # Change to your test case name
        "task_num": "1",  # Change to your test task number
        "instruction_text": "Install pump assembly following standard procedure",
        "data_by_header": {
            "TaskID": "1",  # This will be used to find reference frames folder: {case}_{TaskID}
            "TaskDescription": "Install pump assembly"
        },
        "data_by_column": {
            "Column_1": "1"  # Fallback for TaskID
        }
    }
    print(f"✓ Task data prepared: case={task_data['case']}, TaskID={task_data['data_by_header']['TaskID']}")
    
    # Test diagnosis workflow
    print("\n[3] Running diagnosis workflow...")
    print("   - Loading current frames from latest folder...")
    print("   - Loading reference frames from reference_frames folder...")
    print("   - Calling Claude API for diagnosis...")
    
    try:
        result = core.diagnose(
            task_data=task_data,
            current_frames_folder=None,  # Uses latest folder automatically
            video_name="test_video"
        )
        
        if result:
            print("\n✓ Diagnosis completed successfully!")
            print(f"\n   Diagnosis Result:")
            print(f"   - Decision: {result.decision}")
            print(f"   - Reason: {result.reason}")
            print(f"   - Overall Score: {result.overall_score:.1f}")
            print(f"   - Safety Score: {result.safety_score:.1f}")
            print(f"   - Spatial Score: {result.spatial_score:.1f}")
            print(f"   - Operation Score: {result.operation_score:.1f}")
            print(f"   - Critical Issues: {len(result.critical)}")
            print(f"   - Major Issues: {len(result.major)}")
            print(f"   - Minor Issues: {len(result.minor)}")
            if result.summary:
                print(f"   - Summary: {result.summary[:100]}...")
        else:
            print("\n✗ Diagnosis failed - check logs for details")
            return
            
    except Exception as e:
        print(f"\n✗ Diagnosis workflow failed: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Test frame selection workflow (optional)
    print("\n[4] Testing frame selection workflow (optional)...")
    try:
        frame_result = core.select_best_frame(
            task_data=task_data,
            current_frames=None  # Uses frames from diagnosis
        )
        
        if frame_result:
            print("✓ Frame selection completed successfully!")
            print(f"\n   Frame Selection Result:")
            print(f"   - Selected Frame: {frame_result.selected_frame_name}")
            print(f"   - Camera Side: {frame_result.camera_side}")
            print(f"   - Frame Index: {frame_result.frame_index}")
            print(f"   - Confidence Score: {frame_result.confidence_score:.2f}")
            print(f"   - Frame Path: {frame_result.selected_frame_path}")
        else:
            print("⚠ Frame selection skipped or failed (this is optional)")
    except Exception as e:
        print(f"⚠ Frame selection failed: {e} (this is optional)")
    
    print("\n" + "=" * 60)
    print("Test workflow completed!")
    print("=" * 60)
    print("\nNote: Check the following directories for output files:")
    print(f"   - Diagnosis results: {core.diagnosis_results_path}")
    print(f"   - Frame selection results: {core.frame_selection_output_path}")


if __name__ == "__main__":
    main()
