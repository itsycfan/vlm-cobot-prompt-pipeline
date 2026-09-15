"""
Semantic Diagnosis Layer - Frame Selection Module.

This module selects the best frame that contains complete operation points from stereo vision keyframes.
It uses Claude VLM to analyze reference frames and current operation frames together with assembly instructions
to determine which frame best captures the complete operation.

Features:
- Loads reference frames from both left and right cameras
- Loads current operation frames from both left and right cameras
- Accepts manual assembly instructions input
- Uses Claude VLM to analyze and select the best frame
- Outputs selected frame and analysis report
"""

import json
import base64
import requests
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field, asdict
import shutil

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


@dataclass
class FrameSelectionResult:
    """Result of frame selection analysis."""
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


class FrameSelector:
    """
    Frame selector for stereo vision system.
    
    Analyzes stereo keyframes to select the best frame that contains
    complete operation points using Claude VLM.
    """
    
    def __init__(self, config=None):
        """
        Initialize frame selector.
        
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
        
        # Load API configurations (Claude as primary, GPT as fallback)
        system_json_path = Path(__file__).parent / "data" / "00_configs" / "system.json"
        if system_json_path.exists():
            with open(system_json_path, 'r', encoding='utf-8') as f:
                system_config = json.load(f)
                
                # Claude configuration (primary)
                vlm_config = system_config.get("vlm", {})
                self.claude_model = vlm_config.get("model", "claude-sonnet-4-5-20250929")
                self.claude_api_key = vlm_config.get("api_key", "")
                self.claude_base_url = vlm_config.get("base_url", "https://api.anthropic.com/v1")
                self.claude_temperature = vlm_config.get("temperature", 0.7)
                # Increase max_tokens for frame selection (needs more tokens for detailed analysis)
                self.claude_max_tokens = vlm_config.get("max_tokens", 4000)
                self.claude_timeout = vlm_config.get("timeout", 30)
                
                # GPT configuration (fallback)
                llm_config = system_config.get("llm", {})
                self.gpt_model = llm_config.get("model", "gpt-4o")
                self.gpt_api_key = llm_config.get("api_key", "")
                self.gpt_base_url = llm_config.get("base_url", "https://api.openai.com/v1")
                self.gpt_temperature = llm_config.get("temperature", 0.7)
                self.gpt_max_tokens = llm_config.get("max_tokens", 2000)
                self.gpt_timeout = llm_config.get("timeout", 30)
        else:
            # Defaults
            self.claude_model = "claude-sonnet-4-5-20250929"
            self.claude_api_key = ""
            self.claude_base_url = "https://api.anthropic.com/v1"
            self.claude_temperature = 0.7
            # Increase max_tokens for frame selection (needs more tokens for detailed analysis)
            self.claude_max_tokens = 4000
            self.claude_timeout = 30
            
            self.gpt_model = "gpt-4o"
            self.gpt_api_key = ""
            self.gpt_base_url = "https://api.openai.com/v1"
            self.gpt_temperature = 0.7
            self.gpt_max_tokens = 2000
            self.gpt_timeout = 30
        
        # Set default to Claude
        self.model = self.claude_model
        self.api_key = self.claude_api_key
        self.base_url = self.claude_base_url
        self.temperature = self.claude_temperature
        self.max_tokens = self.claude_max_tokens
        self.timeout = self.claude_timeout
        
        # Get paths
        current_dir = Path(__file__).parent
        if self.config:
            try:
                # Try to get extracted_frames path from config
                self.extracted_frames_path = self.config.get_path("paths.multimodal_perception.extracted_frames")
                # Try to get output path from config
                try:
                    self.output_path = self.config.get_path("paths.semantic_diagnosis.frame_results")
                except Exception:
                    self.output_path = str(current_dir / "data" / "Layer2STD" / "frame_results")
            except Exception:
                # Fallback paths
                self.extracted_frames_path = str(current_dir / "data" / "Layer1MMP" / "extracted_frames")
                self.output_path = str(current_dir / "data" / "Layer2STD" / "frame_results")
        else:
            # Fallback paths
            self.extracted_frames_path = str(current_dir / "data" / "Layer1MMP" / "extracted_frames")
            self.output_path = str(current_dir / "data" / "Layer2STD" / "frame_results")
        
        # Reference frames path (not in config, use direct path)
        self.reference_frames_path = str(current_dir / "data" / "Layer1MMP" / "reference_frames")
        
        # Ensure output directory exists
        os.makedirs(self.output_path, exist_ok=True)
    
    def load_reference_frames(self) -> Tuple[List[Dict], List[Dict]]:
        """
        Load reference frames from reference_frames directory.
        
        Returns:
            Tuple of (left_frames, right_frames), each is a list of dicts with:
            - 'frame_name': str
            - 'frame_path': str
            - 'image_base64': str
            - 'frame_index': int
        """
        left_frames = []
        right_frames = []
        
        ref_path = Path(self.reference_frames_path)
        if not ref_path.exists():
            if self.logger:
                self.logger.warning(f"Reference frames path not found: {ref_path}")
            return left_frames, right_frames
        
        # Find all frame files
        frame_files = sorted(ref_path.glob("frame_*.jpg"))
        
        for frame_file in frame_files:
            try:
                # Determine if left or right camera
                frame_name = frame_file.name
                if frame_name.endswith("_left.jpg"):
                    camera_side = "left"
                elif frame_name.endswith("_right.jpg"):
                    camera_side = "right"
                else:
                    # Try to infer from filename pattern
                    if "_left" in frame_name:
                        camera_side = "left"
                    elif "_right" in frame_name:
                        camera_side = "right"
                    else:
                        if self.logger:
                            self.logger.warning(f"Could not determine camera side for {frame_name}, skipping")
                        continue
                
                # Read and encode image
                with open(frame_file, 'rb') as f:
                    image_data = f.read()
                b64 = base64.b64encode(image_data).decode('utf-8')
                
                # Extract frame index from filename (e.g., "frame_0048_right.jpg" -> 48)
                frame_idx_str = frame_name.replace("frame_", "").replace("_left.jpg", "").replace("_right.jpg", "")
                try:
                    frame_idx = int(frame_idx_str)
                except ValueError:
                    frame_idx = len(left_frames) + len(right_frames)
                
                frame_data = {
                    'frame_name': frame_name,
                    'frame_path': str(frame_file),
                    'image_base64': b64,
                    'frame_index': frame_idx,
                    'camera_side': camera_side
                }
                
                if camera_side == "left":
                    left_frames.append(frame_data)
                else:
                    right_frames.append(frame_data)
                    
            except Exception as e:
                if self.logger:
                    self.logger.warning(f"Failed to load reference frame {frame_file}: {e}")
                continue
        
        # Sort by frame index
        left_frames.sort(key=lambda x: x['frame_index'])
        right_frames.sort(key=lambda x: x['frame_index'])
        
        if self.logger:
            self.logger.info(f"Loaded {len(left_frames)} left and {len(right_frames)} right reference frames")
        
        return left_frames, right_frames
    
    def load_current_frames(self, frames_folder: Optional[str] = None) -> Tuple[List[Dict], List[Dict]]:
        """
        Load current operation frames from extracted_frames directory.
        
        Args:
            frames_folder: Path to folder containing extracted frames. 
                          If None, uses the latest folder in extracted_frames_path.
        
        Returns:
            Tuple of (left_frames, right_frames), each is a list of dicts with:
            - 'frame_name': str
            - 'frame_path': str
            - 'image_base64': str
            - 'frame_index': int
        """
        left_frames = []
        right_frames = []
        
        if frames_folder is None:
            frames_folder = self._get_latest_frames_folder()
            if not frames_folder:
                if self.logger:
                    self.logger.warning("No frames folder found in extracted_frames")
                return left_frames, right_frames
        
        frames_path = Path(frames_folder)
        if not frames_path.exists():
            if self.logger:
                self.logger.error(f"Frames folder not found: {frames_path}")
            return left_frames, right_frames
        
        # Find all frame files
        frame_files = sorted(frames_path.glob("frame_*.jpg"))
        
        for frame_file in frame_files:
            try:
                # Determine if left or right camera
                frame_name = frame_file.name
                if frame_name.endswith("_left.jpg"):
                    camera_side = "left"
                elif frame_name.endswith("_right.jpg"):
                    camera_side = "right"
                else:
                    # Try to infer from filename pattern
                    if "_left" in frame_name:
                        camera_side = "left"
                    elif "_right" in frame_name:
                        camera_side = "right"
                    else:
                        if self.logger:
                            self.logger.warning(f"Could not determine camera side for {frame_name}, skipping")
                        continue
                
                # Read and encode image
                with open(frame_file, 'rb') as f:
                    image_data = f.read()
                b64 = base64.b64encode(image_data).decode('utf-8')
                
                # Extract frame index from filename
                frame_idx_str = frame_name.replace("frame_", "").replace("_left.jpg", "").replace("_right.jpg", "")
                try:
                    frame_idx = int(frame_idx_str)
                except ValueError:
                    frame_idx = len(left_frames) + len(right_frames)
                
                frame_data = {
                    'frame_name': frame_name,
                    'frame_path': str(frame_file),
                    'image_base64': b64,
                    'frame_index': frame_idx,
                    'camera_side': camera_side
                }
                
                if camera_side == "left":
                    left_frames.append(frame_data)
                else:
                    right_frames.append(frame_data)
                    
            except Exception as e:
                if self.logger:
                    self.logger.warning(f"Failed to load current frame {frame_file}: {e}")
                continue
        
        # Sort by frame index
        left_frames.sort(key=lambda x: x['frame_index'])
        right_frames.sort(key=lambda x: x['frame_index'])
        
        if self.logger:
            self.logger.info(f"Loaded {len(left_frames)} left and {len(right_frames)} right current frames from {frames_path}")
        
        return left_frames, right_frames
    
    def _get_latest_frames_folder(self) -> Optional[str]:
        """
        Get the latest frames folder from extracted_frames_path.
        Only selects folders ending with '_stereo_frames' (excludes '_stereo_frames_viz').
        
        Returns:
            Path to the latest folder, or None if not found.
        """
        try:
            extracted_frames_dir = Path(self.extracted_frames_path)
            if not extracted_frames_dir.exists():
                return None
            
            # Get all subdirectories that end with '_stereo_frames' (not '_stereo_frames_viz')
            folders = [
                f for f in extracted_frames_dir.iterdir() 
                if f.is_dir() and f.name.endswith('_stereo_frames') and not f.name.endswith('_stereo_frames_viz')
            ]
            
            if not folders:
                if self.logger:
                    self.logger.warning("No folders ending with '_stereo_frames' found")
                return None
            
            # Sort by modification time (newest first)
            folders.sort(key=lambda x: x.stat().st_mtime, reverse=True)
            
            selected_folder = folders[0]
            if self.logger:
                self.logger.info(f"Selected latest stereo frames folder: {selected_folder.name}")
            
            return str(selected_folder)
            
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to get latest frames folder: {e}")
            return None
    
    def select_best_frame(
        self,
        assembly_instructions: str,
        frames_folder: Optional[str] = None
    ) -> Optional[FrameSelectionResult]:
        """
        Select the best frame that contains complete operation points.
        
        Args:
            assembly_instructions: Manual assembly instructions provided by user
            frames_folder: Path to folder containing extracted frames. 
                          If None, uses the latest folder.
        
        Returns:
            FrameSelectionResult object, or None if failed.
        """
        if not self.claude_api_key and not self.gpt_api_key:
            if self.logger:
                self.logger.error("Neither Claude nor GPT API key configured")
            return None
        
        # Load current frames only (no reference frames needed)
        curr_left, curr_right = self.load_current_frames(frames_folder)
        if not curr_left and not curr_right:
            if self.logger:
                self.logger.error("No current frames loaded")
            return None
        
        if self.logger:
            self.logger.info(f"Loaded {len(curr_left)} left and {len(curr_right)} right frames for analysis")
        
        # Prepare content for API (only current frames + assembly instructions)
        content = self._prepare_content(curr_left, curr_right, assembly_instructions)
        
        # Build prompt
        prompt = self._build_selection_prompt(assembly_instructions)
        
        # Log content summary for debugging
        if self.logger:
            image_count = sum(1 for item in content if item.get("type") == "image")
            text_count = sum(1 for item in content if item.get("type") == "text")
            self.logger.info(f"Prepared content: {image_count} images, {text_count} text items")
            self.logger.info(f"Assembly instructions: {assembly_instructions[:100]}...")
        
        # Call API (try Claude first, fallback to GPT if fails)
        response_text = self._call_api_with_fallback(content, prompt)
        
        if not response_text:
            return None
        
        # Parse response
        result = self._parse_response(response_text, assembly_instructions, curr_left, curr_right)
        
        if result:
            # Save result
            self._save_result(result, frames_folder)
        
        return result
    
    def _prepare_content(
        self,
        curr_left: List[Dict],
        curr_right: List[Dict],
        assembly_instructions: str
    ) -> List[Dict]:
        """
        Prepare content array for API (only current frames, no reference frames).
        
        Args:
            curr_left: Current left camera frames
            curr_right: Current right camera frames
            assembly_instructions: Assembly instructions
        
        Returns:
            List of content items for API
        """
        content = []
        
        # Add assembly instructions first
        content.append({
            "type": "text",
            "text": f"ASSEMBLY INSTRUCTIONS:\n{assembly_instructions}\n\n"
        })
        
        # Add current frames from both cameras
        content.append({"type": "text", "text": "\n=== OPERATION FRAMES TO SELECT FROM ===\n"})
        
        if curr_left:
            content.append({"type": "text", "text": "LEFT CAMERA:\n"})
            for i, frame in enumerate(curr_left, 1):
                content.append({"type": "text", "text": f"Left-{i}: {frame['frame_name']}"})
                content.append({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": frame['image_base64']
                    }
                })
        
        if curr_right:
            content.append({"type": "text", "text": "\nRIGHT CAMERA:\n"})
            for i, frame in enumerate(curr_right, 1):
                content.append({"type": "text", "text": f"Right-{i}: {frame['frame_name']}"})
                content.append({
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": frame['image_base64']
                    }
                })
        
        return content
    
    def _build_selection_prompt(self, assembly_instructions: str) -> str:
        """
        Build prompt for frame selection.
        
        Args:
            assembly_instructions: Assembly instructions
        
        Returns:
            Prompt string
        """
        prompt = f"""You are analyzing stereo vision keyframes to select the best frame that contains complete operation points.

ASSEMBLY INSTRUCTIONS:
{assembly_instructions}

{'='*70}
TASK: SELECT BEST FRAME
{'='*70}

You have been provided with:
1. OPERATION FRAMES: Keyframes from both LEFT and RIGHT cameras (typically 5 frames per camera)
2. ASSEMBLY INSTRUCTIONS: The specific operation requirements

YOUR TASK:
Analyze all operation frames and select the ONE frame (from either left or right camera) that BEST captures the complete operation points according to the assembly instructions.

SELECTION CRITERIA:
1. COMPLETENESS: The frame should show all key operation points mentioned in the assembly instructions
2. VISIBILITY: The frame should clearly show the operation area without significant occlusion
3. QUALITY: The frame should have good visibility of components, hand positions, and spatial relationships
4. RELEVANCE: The frame should capture the critical moment of the operation

CONSIDERATIONS:
- Some operations may be better visible from the LEFT camera, others from the RIGHT camera
- Consider which camera angle provides better visibility of the operation points
- The selected frame should represent the moment when the operation is most clearly visible
- Pay attention to the assembly instructions to identify what components or actions should be visible

OUTPUT FORMAT:
Return a JSON object with the following structure:
{{
    "selected_frame_name": "<exact filename of the selected frame, e.g., 'frame_0079_left.jpg'>",
    "camera_side": "<'left' or 'right'>",
    "frame_index": <integer frame index>,
    "confidence_score": <0.0-1.0, how confident you are in this selection>,
    "reasoning": "<detailed explanation of why this frame was selected>",
    "analysis_report": "<comprehensive analysis of all frames, comparing them and explaining the selection>",
    "alternative_frames": [
        {{
            "frame_name": "<frame filename>",
            "camera_side": "<'left' or 'right'>",
            "frame_index": <integer>,
            "score": <0.0-1.0>,
            "reason": "<why this frame was considered but not selected>"
        }}
    ]
}}

IMPORTANT:
- You must select exactly ONE frame
- The frame_name must match exactly one of the provided current frame filenames
- Provide detailed reasoning for your selection
- Include analysis of why other frames were not selected
- Keep the analysis_report and reasoning concise but complete to ensure the JSON is not truncated
- The JSON response must be complete and valid - ensure all strings are properly closed
"""
        return prompt
    
    def _call_api_with_fallback(self, content: List[Dict], prompt: str) -> Optional[str]:
        """
        Call API with automatic fallback: try Claude first, then GPT if Claude fails.
        
        Args:
            content: List of content items (images and text)
            prompt: Text prompt
        
        Returns:
            Response text, or None if both APIs failed.
        """
        # Try Claude first (primary)
        if self.claude_api_key:
            if self.logger:
                self.logger.info("Attempting to call Claude API...")
            response_text = self._call_claude_api(content, prompt)
            if response_text:
                if self.logger:
                    self.logger.info("Claude API call successful")
                return response_text
            else:
                if self.logger:
                    self.logger.warning("Claude API call failed, falling back to GPT...")
        else:
            if self.logger:
                self.logger.warning("Claude API key not configured, using GPT...")
        
        # Fallback to GPT
        if self.gpt_api_key:
            if self.logger:
                self.logger.info("Attempting to call GPT API...")
            response_text = self._call_gpt_api(content, prompt)
            if response_text:
                if self.logger:
                    self.logger.info("GPT API call successful")
                return response_text
            else:
                if self.logger:
                    self.logger.error("GPT API call also failed")
        else:
            if self.logger:
                self.logger.error("GPT API key not configured, cannot proceed")
        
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
            
            # Verify content structure
            if self.logger:
                image_count = sum(1 for item in full_content if item.get("type") == "image")
                text_count = sum(1 for item in full_content if item.get("type") == "text")
                self.logger.info(f"Sending to Claude: {image_count} images, {text_count} text items")
            
            payload = {
                "model": self.claude_model,
                "messages": [{
                    "role": "user",
                    "content": full_content
                }],
                "max_tokens": self.claude_max_tokens,
                "temperature": self.claude_temperature
            }
            
            # Add system prompt for JSON mode
            payload["system"] = "You must respond with valid JSON only. Do not include any markdown formatting, code blocks, or additional text. Return only the raw JSON object."
            
            headers = {
                "x-api-key": self.claude_api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json"
            }
            
            if self.logger:
                self.logger.info(f"Calling Claude API (model: {self.claude_model}, timeout: {self.claude_timeout}s)...")
            
            import time
            start_time = time.time()
            
            response = requests.post(
                f"{self.claude_base_url}/messages",
                headers=headers,
                json=payload,
                timeout=self.claude_timeout
            )
            
            elapsed_time = time.time() - start_time
            if self.logger:
                self.logger.info(f"Claude API call completed in {elapsed_time:.2f} seconds")
            
            response.raise_for_status()
            result = response.json()
            
            if "content" in result and len(result["content"]) > 0:
                response_text = result["content"][0]["text"]
                # Log response summary for debugging
                if self.logger:
                    self.logger.info(f"Claude response received (length: {len(response_text)} chars)")
                    self.logger.debug(f"Claude response (first 200 chars): {response_text[:200]}")
                return response_text
            else:
                if self.logger:
                    self.logger.error("No content in Claude response")
                    if "content" in result:
                        self.logger.error(f"Response structure: {list(result.keys())}")
                return None
                
        except Exception as e:
            if self.logger:
                self.logger.error(f"Claude API call failed: {e}")
                import traceback
                self.logger.error(f"Traceback: {traceback.format_exc()}")
            return None
    
    def _call_gpt_api(self, content: List[Dict], prompt: str) -> Optional[str]:
        """
        Call GPT API (GPT-4o with vision) with multiple images.
        
        Args:
            content: List of content items (images and text)
            prompt: Text prompt
        
        Returns:
            Response text, or None if failed.
        """
        try:
            # Convert content format for GPT API
            # GPT-4o vision API uses similar format but with slight differences
            gpt_content = []
            
            for item in content:
                if item.get("type") == "text":
                    gpt_content.append({
                        "type": "text",
                        "text": item.get("text", "")
                    })
                elif item.get("type") == "image":
                    # GPT-4o vision uses the same base64 format
                    gpt_content.append({
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{item['source']['data']}"
                        }
                    })
            
            # Add prompt to content
            gpt_content.append({
                "type": "text",
                "text": prompt
            })
            
            payload = {
                "model": self.gpt_model,
                "messages": [
                    {
                        "role": "system",
                        "content": "You must respond with valid JSON only. Do not include any markdown formatting, code blocks, or additional text. Return only the raw JSON object."
                    },
                    {
                        "role": "user",
                        "content": gpt_content
                    }
                ],
                "max_tokens": self.gpt_max_tokens,
                "temperature": self.gpt_temperature
            }
            
            headers = {
                "Authorization": f"Bearer {self.gpt_api_key}",
                "Content-Type": "application/json"
            }
            
            response = requests.post(
                f"{self.gpt_base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=self.gpt_timeout
            )
            
            response.raise_for_status()
            result = response.json()
            
            if "choices" in result and len(result["choices"]) > 0:
                return result["choices"][0]["message"]["content"]
            else:
                if self.logger:
                    self.logger.error("No content in GPT response")
                return None
                
        except Exception as e:
            if self.logger:
                self.logger.error(f"GPT API call failed: {e}")
            return None
    
    def _parse_response(
        self,
        text: str,
        assembly_instructions: str,
        curr_left: List[Dict],
        curr_right: List[Dict]
    ) -> Optional[FrameSelectionResult]:
        """
        Parse API response JSON.
        Handles both plain JSON and JSON wrapped in markdown code blocks.
        
        Args:
            text: Response text from API
            assembly_instructions: Assembly instructions
            curr_left: Current left frames
            curr_right: Current right frames
        
        Returns:
            FrameSelectionResult object, or None if failed.
        """
        try:
            # First, try to extract JSON from markdown code blocks if present
            cleaned_text = text
            if "```json" in text:
                # Extract content between ```json and ```
                start_marker = text.find("```json") + 7
                end_marker = text.find("```", start_marker)
                if end_marker > start_marker:
                    cleaned_text = text[start_marker:end_marker].strip()
            elif "```" in text:
                # Extract content between ``` and ```
                start_marker = text.find("```") + 3
                end_marker = text.find("```", start_marker)
                if end_marker > start_marker:
                    cleaned_text = text[start_marker:end_marker].strip()
            
            # Extract JSON using the same simple method as Layer2STD_core.py
            start = cleaned_text.find('{')
            end = cleaned_text.rfind('}') + 1
            if start < 0 or end <= start:
                if self.logger:
                    self.logger.error("No JSON found in response")
                    # Save raw response for debugging
                    self._save_debug_response(text)
                return None
            
            json_text = cleaned_text[start:end]
            
            # Try to parse JSON, with error handling for truncated responses
            try:
                data = json.loads(json_text)
            except json.JSONDecodeError as e:
                if self.logger:
                    self.logger.warning(f"JSON parse error: {e}")
                    self.logger.warning(f"Attempting to fix truncated JSON...")
                
                # Try to fix common truncation issues
                # If JSON is truncated, try to close it properly
                if json_text.count('{') > json_text.count('}'):
                    # Missing closing braces
                    missing_braces = json_text.count('{') - json_text.count('}')
                    # Try to close arrays and objects
                    if '"alternative_frames"' in json_text and json_text.count('[') > json_text.count(']'):
                        # Close array
                        json_text += ']'
                    # Close objects
                    for _ in range(missing_braces):
                        json_text += '}'
                
                # Try parsing again
                try:
                    data = json.loads(json_text)
                    if self.logger:
                        self.logger.info("Successfully fixed truncated JSON")
                except json.JSONDecodeError as e2:
                    if self.logger:
                        self.logger.error(f"Failed to fix JSON: {e2}")
                        self.logger.error(f"JSON text (last 500 chars): {json_text[-500:]}")
                    # Save debug info
                    self._save_debug_response(text, json_text)
                    return None
            
            # Find the selected frame (data is already parsed above)
            selected_frame_name = data.get('selected_frame_name', '')
            camera_side = data.get('camera_side', '').lower()
            
            # Search for the frame in current frames
            selected_frame_data = None
            all_frames = curr_left + curr_right
            
            for frame in all_frames:
                if frame['frame_name'] == selected_frame_name:
                    selected_frame_data = frame
                    break
            
            if not selected_frame_data:
                if self.logger:
                    self.logger.warning(f"Selected frame {selected_frame_name} not found in loaded frames")
                # Try to find by camera side and frame index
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
            
            result = FrameSelectionResult(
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
            
            return result
            
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to parse response: {e}")
                # Save raw response for debugging
                self._save_debug_response(text)
            return None
    
    def _save_stereo_pair_frame(
        self,
        result: FrameSelectionResult,
        frames_folder: Optional[str] = None,
        timestamp: Optional[str] = None
    ) -> None:
        """
        Save stereo pair frames for disparity matching.
        For the selected frame, also saves the corresponding frame from the other camera.
        
        Args:
            result: FrameSelectionResult object
            frames_folder: Original frames folder path
            timestamp: Timestamp string for folder naming
        """
        try:
            current_dir = Path(__file__).parent
            pair_output_dir = current_dir / "data" / "Layer3SVA" / "stereo_XYZ_Results" / "selected_pair_frame"
            
            # Generate folder name with timestamp
            if timestamp is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            folder_name = f"{timestamp}_selected_pair_frame"
            pair_dir = pair_output_dir / folder_name
            pair_dir.mkdir(parents=True, exist_ok=True)
            
            # Get frame index and camera side
            frame_idx = result.frame_index
            selected_camera = result.camera_side.lower()
            other_camera = "right" if selected_camera == "left" else "left"
            
            # Copy selected frame to pair directory
            selected_frame_src = Path(result.selected_frame_path)
            if selected_frame_src.exists():
                selected_frame_dst = pair_dir / result.selected_frame_name
                shutil.copy2(selected_frame_src, selected_frame_dst)
            
            # Find corresponding frame from the other camera
            if frames_folder is None:
                frames_folder = self._get_latest_frames_folder()
            
            if frames_folder:
                frames_path = Path(frames_folder)
                
                # Look for corresponding frame from the other camera
                other_frame_pattern = f"frame_{frame_idx:04d}_{other_camera}.jpg"
                other_frame_path = frames_path / other_frame_pattern
                
                if other_frame_path.exists():
                    # Copy corresponding frame to pair directory
                    other_frame_dst = pair_dir / other_frame_pattern
                    shutil.copy2(other_frame_path, other_frame_dst)
                    
                    if self.logger:
                        self.logger.info(f"Saved stereo pair frames: {result.selected_frame_name} and {other_frame_pattern} to {pair_dir}")
                else:
                    if self.logger:
                        self.logger.warning(f"Corresponding {other_camera} frame not found: {other_frame_pattern}")
            else:
                if self.logger:
                    self.logger.warning("Frames folder not available, cannot find corresponding frame")
                    
        except Exception as e:
            if self.logger:
                self.logger.warning(f"Failed to save stereo pair frame: {e}")
    
    def _save_debug_response(self, raw_text: str, json_text: Optional[str] = None) -> None:
        """
        Save raw response for debugging purposes.
        
        Args:
            raw_text: Raw response text
            json_text: Extracted JSON text (if available)
        """
        try:
            debug_dir = Path(self.output_path) / "debug"
            os.makedirs(debug_dir, exist_ok=True)
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Save raw response
            raw_file = debug_dir / f"{timestamp}_raw_response.txt"
            with open(raw_file, 'w', encoding='utf-8') as f:
                f.write(raw_text)
            
            # Save extracted JSON if available
            if json_text:
                json_file = debug_dir / f"{timestamp}_extracted_json.txt"
                with open(json_file, 'w', encoding='utf-8') as f:
                    f.write(json_text)
            
            if self.logger:
                self.logger.info(f"Saved debug response to: {debug_dir}")
                
        except Exception as e:
            if self.logger:
                self.logger.warning(f"Failed to save debug response: {e}")
    
    def _save_result(self, result: FrameSelectionResult, frames_folder: Optional[str] = None) -> str:
        """
        Save frame selection result and copy selected frame to output directory.
        Also saves stereo pair frames for disparity matching.
        
        Args:
            result: FrameSelectionResult object
            frames_folder: Original frames folder path
        
        Returns:
            Path to saved result directory
        """
        try:
            # Create output directory with timestamp
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_dir = Path(self.output_path) / f"{timestamp}_frame_selection"
            os.makedirs(output_dir, exist_ok=True)
            
            # Copy selected frame to output directory
            selected_frame_src = Path(result.selected_frame_path)
            if selected_frame_src.exists():
                selected_frame_dst = output_dir / result.selected_frame_name
                shutil.copy2(selected_frame_src, selected_frame_dst)
                result.selected_frame_path = str(selected_frame_dst)
            
            # Save stereo pair frames for disparity matching
            self._save_stereo_pair_frame(result, frames_folder, timestamp)
            
            # Save analysis report as JSON
            result_dict = {
                'timestamp': result.timestamp,
                'assembly_instructions': result.assembly_instructions,
                'selected_frame': {
                    'frame_name': result.selected_frame_name,
                    'frame_path': result.selected_frame_path,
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
            
            # Save analysis report as text file
            report_path = output_dir / "analysis_report.txt"
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write("=" * 70 + "\n")
                f.write("FRAME SELECTION ANALYSIS REPORT\n")
                f.write("=" * 70 + "\n\n")
                f.write(f"Timestamp: {result.timestamp}\n")
                f.write(f"Assembly Instructions: {result.assembly_instructions}\n\n")
                f.write(f"Selected Frame: {result.selected_frame_name}\n")
                f.write(f"Camera Side: {result.camera_side.upper()}\n")
                f.write(f"Frame Index: {result.frame_index}\n")
                f.write(f"Confidence Score: {result.confidence_score:.2f}\n\n")
                f.write("=" * 70 + "\n")
                f.write("REASONING\n")
                f.write("=" * 70 + "\n\n")
                f.write(result.reasoning + "\n\n")
                f.write("=" * 70 + "\n")
                f.write("DETAILED ANALYSIS\n")
                f.write("=" * 70 + "\n\n")
                f.write(result.analysis_report + "\n\n")
                if result.alternative_frames:
                    f.write("=" * 70 + "\n")
                    f.write("ALTERNATIVE FRAMES\n")
                    f.write("=" * 70 + "\n\n")
                    for alt in result.alternative_frames:
                        f.write(f"Frame: {alt.get('frame_name', 'N/A')}\n")
                        f.write(f"Camera: {alt.get('camera_side', 'N/A').upper()}\n")
                        f.write(f"Score: {alt.get('score', 0.0):.2f}\n")
                        f.write(f"Reason: {alt.get('reason', 'N/A')}\n\n")
            
            if self.logger:
                self.logger.info(f"Saved frame selection result to: {output_dir}")
            
            return str(output_dir)
            
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to save result: {e}")
            return ""


def main():
    """Test function for FrameSelector module."""
    print("=" * 60)
    print("Testing FrameSelector Module")
    print("=" * 60)
    
    # Initialize
    selector = FrameSelector()
    print(f"\n✓ FrameSelector initialized")
    print(f"  Primary API: Claude ({selector.claude_model})")
    print(f"  Fallback API: GPT ({selector.gpt_model})")
    print(f"  Reference frames path: {selector.reference_frames_path}")
    print(f"  Extracted frames path: {selector.extracted_frames_path}")
    print(f"  Output path: {selector.output_path}")
    
    if not selector.claude_api_key and not selector.gpt_api_key:
        print("\n⚠ Neither Claude nor GPT API key configured, skipping frame selection test")
        return
    
    # Test loading current frames
    print("\n1. Testing current frames loading...")
    curr_left, curr_right = selector.load_current_frames()
    if not curr_left and not curr_right:
        print("  ⚠ No current frames found")
        return
    print(f"  ✓ Loaded {len(curr_left)} left and {len(curr_right)} right current frames")
    
    # Get assembly instructions from user
    print("\n2. Frame selection test...")
    print("  Please enter assembly instructions:")
    assembly_instructions = input("  > ").strip()
    
    if not assembly_instructions:
        print("  ⚠ No assembly instructions provided, using default")
        assembly_instructions = "Assemble components according to standard procedure"
    
    # Perform frame selection
    print(f"\n3. Performing frame selection...")
    result = selector.select_best_frame(assembly_instructions)
    
    if result:
        print(f"  ✓ Frame selection complete:")
        print(f"    Selected Frame: {result.selected_frame_name}")
        print(f"    Camera Side: {result.camera_side.upper()}")
        print(f"    Frame Index: {result.frame_index}")
        print(f"    Confidence Score: {result.confidence_score:.2f}")
        print(f"    Output saved to: {selector.output_path}")
    else:
        print(f"  ✗ Frame selection failed")
    
    print("\n" + "=" * 60)
    print("Test completed!")
    print("=" * 60)


if __name__ == "__main__":
    main()
