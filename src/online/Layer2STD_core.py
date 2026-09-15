"""
Semantic Diagnosis Layer - LLM Diagnosis Core Module.

This module implements the LLM-based high-level semantic decision logic for the semantic diagnosis layer.
It uses Claude VLM to analyze key frames from current operation vs reference operation,
performing multi-dimensional semantic analysis and outputting intervention priority scores.

The module:
- Loads reference frames from reference video
- Compares current frames with reference frames using LLM
- Performs three-dimensional scoring (safety, spatial, operation)
- Classifies differences (CRITICAL, MAJOR, MINOR, NEGLIGIBLE)
- Makes final decision (PASS/FAIL) based on thresholds
"""

import json
import base64
import requests
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass, field, asdict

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
    _task_spec_module = importlib.import_module('Layer2STD_task_spec')
    TaskSpecManager = _task_spec_module.TaskSpecManager
except ImportError:
    TaskSpecManager = None

try:
    import importlib
    _prompt_decision_module = importlib.import_module('Layer2STD_prompt')
    DecisionPrompt = _prompt_decision_module.DecisionPrompt
except ImportError:
    DecisionPrompt = None

try:
    import importlib
    _frame_extractor_module = importlib.import_module('Layer1MMP_frame_extractor')
    FrameExtractor = _frame_extractor_module.FrameExtractor
except ImportError:
    FrameExtractor = None

try:
    import importlib
    _vision_module = importlib.import_module('Layer1MMP_vision')
    VisionCapture = _vision_module.VisionCapture
except ImportError:
    VisionCapture = None


@dataclass
class Difference:
    """A single observed difference between current and reference operation."""
    description: str
    is_problem: bool
    severity: str  # CRITICAL, MAJOR, MINOR, NEGLIGIBLE
    category: str  # safety, spatial, operation


@dataclass
class DiagnosisResult:
    """Diagnosis result from LLM analysis."""
    video_name: str
    timestamp: str
    
    # Scores
    safety_score: float
    spatial_score: float
    operation_score: float
    overall_score: float
    
    # Analysis
    differences: List[Difference] = field(default_factory=list)
    summary: str = ""
    
    # Decision
    decision: str = ""  # PASS or FAIL
    reason: str = ""
    
    @property
    def critical(self) -> List[Difference]:
        """Get critical differences."""
        return [d for d in self.differences if d.is_problem and d.severity == 'CRITICAL']
    
    @property
    def major(self) -> List[Difference]:
        """Get major differences."""
        return [d for d in self.differences if d.is_problem and d.severity == 'MAJOR']
    
    @property
    def minor(self) -> List[Difference]:
        """Get minor differences."""
        return [d for d in self.differences if d.is_problem and d.severity == 'MINOR']
    
    @property
    def negligible(self) -> List[Difference]:
        """Get negligible differences."""
        return [d for d in self.differences if not d.is_problem]


class DecisionCore:
    """
    LLM-based diagnosis core for decision layer.
    
    Performs frame-level comparison analysis using Claude VLM,
    outputs three-dimensional scores and makes PASS/FAIL decision.
    """
    
    def __init__(self, config=None):
        """
        Initialize decision core.
        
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
        
        # Initialize task spec manager
        self.task_spec_manager = None
        if TaskSpecManager:
            try:
                self.task_spec_manager = TaskSpecManager(config)
            except Exception:
                self.task_spec_manager = None
        
        # Initialize Decision Prompt manager
        self.prompt_manager = None
        if DecisionPrompt:
            try:
                self.prompt_manager = DecisionPrompt(config)
            except Exception:
                self.prompt_manager = None
        
        # Initialize frame extractor and vision capture
        self.frame_extractor = None
        self.vision_capture = None
        
        if FrameExtractor:
            try:
                self.frame_extractor = FrameExtractor(config)
            except Exception:
                pass
        
        if VisionCapture:
            try:
                self.vision_capture = VisionCapture(config)
            except Exception:
                pass
        
        # Get Claude API configuration
        if self.config:
            self.model = self.config.get("vlm.model", "claude-sonnet-4-5-20250929")
            self.api_key = self.config.get("vlm.api_key", "")
            self.base_url = self.config.get("vlm.base_url", "https://api.anthropic.com/v1")
            self.temperature = self.config.get("vlm.temperature", 0.1)
            self.max_tokens = self.config.get("vlm.max_tokens", 4096)
            self.timeout = self.config.get("vlm.timeout", 30)
            
            # Get decision parameters
            decision_params = self.config.get("decision", {})
            self.critical_threshold = decision_params.get("critical_threshold", 1)
            self.major_threshold = decision_params.get("major_threshold", 2)
            self.score_threshold = decision_params.get("score_threshold", 70.0)
            self.weights = decision_params.get("weights", {
                "w_safety": 0.4,
                "w_spatial": 0.3,
                "w_operation": 0.3
            })
            
            # Get frame extraction parameters (from system config or defaults)
            self.key_frames_count = self.config.get("decision.key_frames", 8)
            self.ref_frames_count = self.config.get("decision.ref_frames", 6)
            self.reference_video_name = self.config.get("decision.reference_video", "OK1")
            
            # If not in system config, try to get from a default location or use hardcoded defaults
            if self.key_frames_count == 8 and self.config:
                # Try alternative config paths
                decision_config = self.config.get("decision", {})
                if isinstance(decision_config, dict):
                    self.key_frames_count = decision_config.get("key_frames", 8)
                    self.ref_frames_count = decision_config.get("ref_frames", 6)
        else:
            # Defaults
            self.model = "claude-sonnet-4-5-20250929"
            self.api_key = ""
            self.base_url = "https://api.anthropic.com/v1"
            self.temperature = 0.1
            self.max_tokens = 4096
            self.timeout = 30
            self.critical_threshold = 1
            self.major_threshold = 2
            self.score_threshold = 70.0
            self.weights = {"w_safety": 0.4, "w_spatial": 0.3, "w_operation": 0.3}
            self.key_frames_count = 8
            self.ref_frames_count = 6
            self.reference_video_name = "OK1"
        
        # Reference frames cache
        self.ref_frames = None
        self._load_reference_frames()
        
        # Get diagnosis results path
        if self.config:
            try:
                self.diagnosis_results_path = self.config.get_path("paths.decision.diagnosis_results")
            except Exception:
                # Fallback path
                current_dir = Path(__file__).parent
                self.diagnosis_results_path = str(current_dir / "data" / "Layer2STD" / "diagnosis_results")
        else:
            # Fallback path
            current_dir = Path(__file__).parent
            self.diagnosis_results_path = str(current_dir / "data" / "decision" / "diagnosis_results")
        
        # Ensure directory exists
        os.makedirs(self.diagnosis_results_path, exist_ok=True)
        
        # Get extracted frames path
        if self.config:
            try:
                self.extracted_frames_path = self.config.get_path("paths.perception.extracted_frames")
            except Exception:
                # Fallback path
                current_dir = Path(__file__).parent
                self.extracted_frames_path = str(current_dir / "data" / "Layer1MMP" / "extracted_frames")
        else:
            # Fallback path
            current_dir = Path(__file__).parent
            self.extracted_frames_path = str(current_dir / "data" / "perception" / "extracted_frames")
    
    def _load_reference_frames(self) -> None:
        """Load reference frames from reference video."""
        if not self.vision_capture or not self.frame_extractor:
            if self.logger:
                self.logger.warning("Vision capture or frame extractor not available")
            return
        
        ref_path = self.vision_capture.find_reference_video(self.reference_video_name)
        if not ref_path:
            if self.logger:
                self.logger.warning(f"Reference video not found: {self.reference_video_name}")
            return
        
        try:
            self.ref_frames = self.frame_extractor.extract(ref_path, self.ref_frames_count)
            if self.ref_frames and self.logger:
                self.logger.info(f"Loaded {len(self.ref_frames)} reference frames from {self.reference_video_name}")
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to load reference frames: {e}")
            self.ref_frames = None
    
    def load_frames_from_folder(self, folder_path: Optional[Union[str, Path]] = None) -> Optional[List[Dict]]:
        """
        Load frames from extracted_frames folder.
        
        Args:
            folder_path: Path to frame folder. If None, uses the latest folder in extracted_frames_path.
            
        Returns:
            List of frame dictionaries with 'image_base64' key, or None if failed.
        """
        try:
            if folder_path is None:
                # Find the latest folder
                folder_path = self._get_latest_frames_folder()
                if not folder_path:
                    if self.logger:
                        self.logger.warning("No frames folder found in extracted_frames")
                    return None
            
            folder_path = Path(folder_path)
            if not folder_path.exists():
                if self.logger:
                    self.logger.error(f"Frames folder not found: {folder_path}")
                return None
            
            # Find all frame images in the folder
            frame_files = sorted(folder_path.glob("frame_*.jpg"))
            if not frame_files:
                if self.logger:
                    self.logger.warning(f"No frame images found in: {folder_path}")
                return None
            
            # Load and encode frames
            frames = []
            for frame_file in frame_files:
                try:
                    # Read image
                    with open(frame_file, 'rb') as f:
                        image_data = f.read()
                    
                    # Encode to base64
                    b64 = base64.b64encode(image_data).decode('utf-8')
                    
                    # Extract frame index from filename (e.g., "frame_0024.jpg" -> 24)
                    frame_idx_str = frame_file.stem.replace("frame_", "")
                    try:
                        frame_idx = int(frame_idx_str)
                    except ValueError:
                        frame_idx = len(frames)
                    
                    frames.append({
                        'frame_idx': frame_idx,
                        'image_base64': b64
                    })
                except Exception as e:
                    if self.logger:
                        self.logger.warning(f"Failed to load frame {frame_file}: {e}")
                    continue
            
            # Sort by frame index
            frames.sort(key=lambda x: x['frame_idx'])
            
            if self.logger:
                self.logger.info(f"Loaded {len(frames)} frames from: {folder_path}")
            
            return frames
            
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to load frames from folder: {e}")
            return None
    
    def _get_latest_frames_folder(self) -> Optional[Path]:
        """
        Get the latest frames folder from extracted_frames_path.
        
        Returns:
            Path to the latest folder, or None if not found.
        """
        try:
            extracted_frames_dir = Path(self.extracted_frames_path)
            if not extracted_frames_dir.exists():
                return None
            
            # Get all subdirectories
            folders = [f for f in extracted_frames_dir.iterdir() if f.is_dir()]
            if not folders:
                return None
            
            # Sort by modification time (newest first)
            folders.sort(key=lambda x: x.stat().st_mtime, reverse=True)
            
            return folders[0]
            
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to get latest frames folder: {e}")
            return None
    
    def diagnose(
        self,
        current_frames: Optional[List[Dict]] = None,
        frames_folder: Optional[Union[str, Path]] = None,
        task_data: Optional[Dict] = None,
        video_name: str = ""
    ) -> Optional[DiagnosisResult]:
        """
        Diagnose current operation by comparing with reference.
        
        Args:
            current_frames: List of current operation frames (with 'image_base64' key).
                           If None, will try to load from frames_folder or latest folder.
            frames_folder: Path to folder containing extracted frames. If None and current_frames is None,
                          will use the latest folder in extracted_frames_path.
            task_data: Task specification data. If None, loads from Excel.
            video_name: Name of current video (for logging)
            
        Returns:
            DiagnosisResult object, or None if failed.
        """
        # Load frames if not provided
        if current_frames is None:
            current_frames = self.load_frames_from_folder(frames_folder)
            if current_frames is None:
                if self.logger:
                    self.logger.error("Failed to load current frames")
                return None
        if not self.api_key:
            if self.logger:
                self.logger.error("Claude API key not configured")
            return None
        
        if not self.ref_frames:
            if self.logger:
                self.logger.error("Reference frames not loaded")
            return None
        
        # Load task data if not provided
        if task_data is None and self.task_spec_manager:
            task_data = self.task_spec_manager.load_task_data()
        
        if not task_data:
            task_data = {}
        
        try:
            # Prepare content for Claude API
            content = self._prepare_content(current_frames)
            
            # Build prompt: priority order:
            # 1. Use prompt_manager.build_prompt() (with task data injection)
            # 2. Load latest prompt version from file and inject task data
            prompt = None
            
            if self.prompt_manager:
                # Method 1: Use prompt_manager to build prompt with task data
                prompt = self.prompt_manager.build_prompt(task_data)
            else:
                # Method 2: Try to load latest prompt version from file
                prompt = self._load_latest_prompt_from_file(task_data)
            
            if not prompt:
                if self.logger:
                    self.logger.error("Failed to load prompt: prompt_manager not available and no saved prompt versions found. Please ensure prompt_decision module is available or save a prompt version first.")
                return None
            
            # Call Claude API
            response_text = self._call_claude_api(content, prompt)
            
            if not response_text:
                return None
            
            # Parse response
            result = self._parse_response(response_text)
            
            if result:
                # Apply decision logic
                result = self._make_decision(result)
                result.video_name = video_name
                result.timestamp = datetime.now().isoformat()
                
                if self.logger:
                    self.logger.log_diagnosis_result({
                        'video_name': video_name,
                        'decision': result.decision,
                        'scores': {
                            'safety': result.safety_score,
                            'spatial': result.spatial_score,
                            'operation': result.operation_score,
                            'overall': result.overall_score
                        },
                        'critical_count': len(result.critical),
                        'major_count': len(result.major)
                    })
                
                # Save diagnosis result to file
                self._save_diagnosis_result(result)
            
            return result
            
        except Exception as e:
            if self.logger:
                self.logger.error(f"Diagnosis error: {e}")
            return None
    
    def _prepare_content(self, current_frames: List[Dict]) -> List[Dict]:
        """
        Prepare content array for Claude API with reference and current frames.
        
        Args:
            current_frames: List of current frames with 'image_base64' key
            
        Returns:
            List of content items for Claude API
        """
        content = []
        
        # Reference frames
        content.append({"type": "text", "text": "\n=== REFERENCE (STANDARD OPERATION) ===\n"})
        for i, ref in enumerate(self.ref_frames, 1):
            content.append({"type": "text", "text": f"Ref-{i}:"})
            content.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": ref['image_base64']
                }
            })
        
        # Current frames
        content.append({"type": "text", "text": "\n=== CURRENT OPERATION (TO EVALUATE) ===\n"})
        for i, frame in enumerate(current_frames, 1):
            content.append({"type": "text", "text": f"Current-{i}:"})
            content.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": frame['image_base64']
                }
            })
        
        return content
    
    def _load_latest_prompt_from_file(self, task_data: Dict) -> Optional[str]:
        """
        Load latest prompt version from prompts folder and inject task data.
        
        This method is used when prompt_manager is not available but we want to
        use the latest saved prompt version instead of hardcoded prompt.
        
        Args:
            task_data: Task specification data to inject into prompt
            
        Returns:
            Prompt string with task data injected, or None if failed.
        """
        try:
            # Get prompts path from config
            prompts_path = None
            if self.config:
                try:
                    prompts_path = self.config.get_path("paths.decision.prompts")
                except Exception:
                    # Fallback path
                    current_dir = Path(__file__).parent
                    prompts_path = str(current_dir / "data" / "Layer2STD" / "prompts")
            else:
                # Fallback path
                current_dir = Path(__file__).parent
                prompts_path = str(current_dir / "data" / "decision" / "prompts")
            
            prompts_dir = Path(prompts_path)
            if not prompts_dir.exists():
                if self.logger:
                    self.logger.warning(f"Prompts directory not found: {prompts_path}")
                return None
            
            # Find latest prompt version file (timestamp_decision_prompt_v*.txt)
            files = list(prompts_dir.glob("*_decision_prompt_v*.txt"))
            if not files:
                if self.logger:
                    self.logger.warning("No saved prompt versions found in prompts folder")
                return None
            
            # Sort by modification time (newest first)
            files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
            latest_file = files[0]
            
            # Read prompt (skip header lines)
            with open(latest_file, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                # Find the separator line and read after it
                prompt_start = 0
                for i, line in enumerate(lines):
                    if '=' * 70 in line:
                        prompt_start = i + 1
                        break
                
                prompt_text = ''.join(lines[prompt_start:]).strip()
            
            # Inject task data into prompt
            if task_data and self.task_spec_manager:
                # Use TaskSpecManager to inject task data
                task_info = self.task_spec_manager.inject_into_prompt(task_data)
                # Replace the task information section in the prompt
                # Find the TASK INFORMATION section and replace it
                if "TASK INFORMATION:" in prompt_text:
                    # Find the start of TASK INFORMATION section
                    task_start = prompt_text.find("TASK INFORMATION:")
                    # Find the next separator or section
                    task_end = prompt_text.find("=" * 70, task_start)
                    if task_end > 0:
                        # Replace the task information section
                        prompt_text = prompt_text[:task_start] + task_info + "\n" + prompt_text[task_end:]
                    else:
                        # If no separator found, insert task info at the beginning
                        prompt_text = task_info + "\n" + prompt_text
                else:
                    # If no TASK INFORMATION section, insert it after the first line
                    first_line_end = prompt_text.find("\n")
                    if first_line_end > 0:
                        prompt_text = prompt_text[:first_line_end+1] + "\n" + task_info + "\n" + prompt_text[first_line_end+1:]
                    else:
                        prompt_text = task_info + "\n" + prompt_text
            
            if self.logger:
                self.logger.info(f"Loaded latest Decision Prompt from: {latest_file}")
            
            return prompt_text
            
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to load latest prompt from file: {e}")
            return None
    
    def _call_claude_api(self, content: List[Dict], prompt: str) -> Optional[str]:
        """
        Call Claude API with multiple images.
        
        Args:
            content: List of content items (images and text)
            prompt: Text prompt
            
        Returns:
            Response text, or None if failed.
        """
        try:
            # Add prompt to content
            full_content = content + [{"type": "text", "text": prompt}]
            
            payload = {
                "model": self.model,
                "messages": [{
                    "role": "user",
                    "content": full_content
                }],
                "max_tokens": self.max_tokens,
                "temperature": self.temperature
            }
            
            # Add system prompt for JSON mode
            payload["system"] = "You must respond with valid JSON only. Do not include any markdown formatting, code blocks, or additional text. Return only the raw JSON object."
            
            headers = {
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json"
            }
            
            response = requests.post(
                f"{self.base_url}/messages",
                headers=headers,
                json=payload,
                timeout=self.timeout
            )
            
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
        """
        Parse Claude response JSON.
        
        Args:
            text: Response text from Claude
            
        Returns:
            DiagnosisResult object, or None if failed.
        """
        try:
            # Extract JSON
            start = text.find('{')
            end = text.rfind('}') + 1
            if start < 0 or end <= start:
                if self.logger:
                    self.logger.error("No JSON found in response")
                return None
            
            data = json.loads(text[start:end])
            
            # Parse differences
            differences = []
            for d in data.get('observed_differences', []):
                differences.append(Difference(
                    description=d.get('description', ''),
                    is_problem=d.get('is_problem', False),
                    severity=d.get('severity', 'NEGLIGIBLE').upper(),
                    category=d.get('category', 'operation')
                ))
            
            result = DiagnosisResult(
                video_name="",
                timestamp=datetime.now().isoformat(),
                safety_score=float(data.get('safety_score', 0)),
                spatial_score=float(data.get('spatial_score', 0)),
                operation_score=float(data.get('operation_score', 0)),
                overall_score=float(data.get('overall_score', 0)),
                differences=differences,
                summary=data.get('summary', '')
            )
            
            return result
            
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to parse response: {e}")
            return None
    
    def _make_decision(self, result: DiagnosisResult) -> DiagnosisResult:
        """
        Apply decision logic based on thresholds.
        
        Args:
            result: DiagnosisResult object
            
        Returns:
            Updated DiagnosisResult with decision and reason
        """
        # Count problems
        n_critical = len(result.critical)
        n_major = len(result.major)
        
        # Rule 1: Critical problems
        if n_critical >= self.critical_threshold:
            result.decision = "FAIL"
            result.reason = f"Critical problem(s): {n_critical}"
            return result
        
        # Rule 2: Major problems
        if n_major >= self.major_threshold:
            result.decision = "FAIL"
            result.reason = f"Major problems: {n_major}"
            return result
        
        # Rule 3: Low score
        if result.overall_score < self.score_threshold:
            result.decision = "FAIL"
            result.reason = f"Score: {result.overall_score:.0f} < {self.score_threshold}"
            return result
        
        # Pass
        result.decision = "PASS"
        result.reason = f"Score: {result.overall_score:.0f}, Critical: {n_critical}, Major: {n_major}"
        
        return result
    
    def _save_diagnosis_result(self, result: DiagnosisResult) -> str:
        """
        Save diagnosis result to JSON file with timestamp prefix.
        
        Args:
            result: DiagnosisResult object to save
            
        Returns:
            Path to saved file
        """
        try:
            # Generate filename with timestamp: YYYYMMDD_HHMMSS_video_name.json
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Clean video name for filename (remove extension, replace spaces/special chars)
            video_name_clean = result.video_name
            if video_name_clean:
                # Remove file extension if present
                video_name_clean = Path(video_name_clean).stem
                # Replace spaces and special characters with underscores
                video_name_clean = "".join(c if c.isalnum() or c in ('-', '_') else '_' for c in video_name_clean)
            else:
                video_name_clean = "unknown"
            
            filename = f"{timestamp}_{video_name_clean}.json"
            filepath = Path(self.diagnosis_results_path) / filename
            
            # Convert result to dictionary
            result_dict = {
                'video_name': result.video_name,
                'timestamp': result.timestamp,
                'scores': {
                    'safety': result.safety_score,
                    'spatial': result.spatial_score,
                    'operation': result.operation_score,
                    'overall': result.overall_score
                },
                'differences': {
                    'total': len(result.differences),
                    'critical': [
                        {
                            'description': d.description,
                            'category': d.category
                        } for d in result.critical
                    ],
                    'major': [
                        {
                            'description': d.description,
                            'category': d.category
                        } for d in result.major
                    ],
                    'minor': [
                        {
                            'description': d.description,
                            'category': d.category
                        } for d in result.minor
                    ],
                    'negligible': [
                        {
                            'description': d.description,
                            'category': d.category
                        } for d in result.negligible
                    ]
                },
                'decision': {
                    'result': result.decision,
                    'reason': result.reason
                },
                'summary': result.summary
            }
            
            # Save to JSON file
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(result_dict, f, indent=2, ensure_ascii=False)
            
            if self.logger:
                self.logger.info(f"Saved diagnosis result to: {filepath}")
            
            return str(filepath)
            
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to save diagnosis result: {e}")
            return ""


def main():
    """Test function for DecisionCore module."""
    print("=" * 60)
    print("Testing DecisionCore Module")
    print("=" * 60)
    
    # Initialize
    core = DecisionCore()
    print(f"\n✓ DecisionCore initialized")
    print(f"  Model: {core.model}")
    print(f"  Reference video: {core.reference_video_name}")
    print(f"  Thresholds: Critical≥{core.critical_threshold}, Major≥{core.major_threshold}, Score<{core.score_threshold}")
    
    if not core.api_key:
        print("\n⚠ API key not configured, skipping diagnosis test")
        return
    
    if not core.ref_frames:
        print("\n⚠ Reference frames not loaded, skipping diagnosis test")
        return
    
    print(f"\n✓ Reference frames loaded: {len(core.ref_frames)} frames")
    
    # Test with a sample video (if available) - use same logic as perc_vision.py
    if core.vision_capture:
        # Try multiple video names (OK2, OK1, exp001, etc.)
        test_video_names = ["OK2", "OK1", "exp001"]
        test_video = None
        
        for video_name in test_video_names:
            # Try to find video in raw_videos folder first
            test_video = core.vision_capture.find_video(video_name)
            
            # If not found, try test/videos folder
            if not test_video:
                if core.vision_capture.config:
                    try:
                        test_videos_path = core.vision_capture.config.get_path("paths.test.videos")
                        test_video = core.vision_capture.find_video(video_name, folder=test_videos_path)
                    except Exception:
                        # Fallback: try relative path
                        current_dir = Path(__file__).parent
                        test_videos_path = str(current_dir / "data" / "test" / "videos")
                        test_video = core.vision_capture.find_video(video_name, folder=test_videos_path)
                else:
                    # Fallback: try relative path
                    current_dir = Path(__file__).parent
                    test_videos_path = str(current_dir / "data" / "test" / "videos")
                    test_video = core.vision_capture.find_video(video_name, folder=test_videos_path)
            
            if test_video:
                break  # Found a video, stop searching
        
        if test_video and core.frame_extractor:
            print(f"\n1. Testing frame extraction and saving...")
            
            # Extract frames
            current_frames = core.frame_extractor.extract(test_video, core.key_frames_count)
            
            if current_frames:
                print(f"  ✓ Extracted {len(current_frames)} current frames")
                
                # Save frames first (as per original logic)
                print(f"\n2. Saving frames...")
                if core.frame_extractor.config:
                    output_dir = core.frame_extractor.config.get_path("paths.perception.extracted_frames")
                else:
                    output_dir = Path(__file__).parent / "data" / "Layer1MMP" / "extracted_frames"
                
                # Extract video name for folder naming
                video_name_clean = Path(test_video).stem
                saved_dir = core.frame_extractor.save_frames(current_frames, output_dir, video_name_clean, add_timestamp=True)
                print(f"  ✓ Saved frames to: {saved_dir}")
                
                # Diagnose using saved frames (as per original logic)
                print(f"\n3. Diagnosing using saved frames...")
                result = core.diagnose(frames_folder=saved_dir, video_name=video_name_clean)
                
                if result:
                    print(f"  ✓ Diagnosis complete:")
                    print(f"    Decision: {result.decision}")
                    print(f"    Reason: {result.reason}")
                    print(f"    Scores: Safety={result.safety_score:.0f}, Spatial={result.spatial_score:.0f}, "
                          f"Operation={result.operation_score:.0f}, Overall={result.overall_score:.0f}")
                    print(f"    Differences: Critical={len(result.critical)}, Major={len(result.major)}, "
                          f"Minor={len(result.minor)}, Negligible={len(result.negligible)}")
                else:
                    print(f"  ✗ Diagnosis failed")
            else:
                print(f"  ✗ Failed to extract frames")
        else:
            # Try to diagnose using latest saved frames if available
            print(f"\n1. Trying to diagnose using latest saved frames...")
            result = core.diagnose(video_name="latest_frames")
            
            if result:
                print(f"  ✓ Diagnosis complete using latest saved frames:")
                print(f"    Decision: {result.decision}")
                print(f"    Reason: {result.reason}")
                print(f"    Scores: Safety={result.safety_score:.0f}, Spatial={result.spatial_score:.0f}, "
                      f"Operation={result.operation_score:.0f}, Overall={result.overall_score:.0f}")
            else:
                print(f"  ⚠ No saved frames found or diagnosis failed")
    
    print("\n" + "=" * 60)
    print("Test completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()

